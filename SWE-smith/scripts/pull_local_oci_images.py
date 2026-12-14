#!/usr/bin/env python3
"""Pull SWE-Gym images into a local OCI layout without Docker."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from threading import Lock
from typing import Any, Callable

import requests


ACCEPT = ", ".join(
    [
        "application/vnd.oci.image.index.v1+json",
        "application/vnd.docker.distribution.manifest.list.v2+json",
        "application/vnd.oci.image.manifest.v1+json",
        "application/vnd.docker.distribution.manifest.v2+json",
    ]
)
MEDIA_TYPE_MAP = {
    "application/vnd.docker.distribution.manifest.v2+json": (
        "application/vnd.oci.image.manifest.v1+json"
    ),
    "application/vnd.docker.container.image.v1+json": (
        "application/vnd.oci.image.config.v1+json"
    ),
    "application/vnd.docker.image.rootfs.diff.tar.gzip": (
        "application/vnd.oci.image.layer.v1.tar+gzip"
    ),
    "application/vnd.docker.image.rootfs.foreign.diff.tar.gzip": (
        "application/vnd.oci.image.layer.nondistributable.v1.tar+gzip"
    ),
}


def read_images(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    if text.lstrip().startswith("["):
        value = json.loads(text)
        if not isinstance(value, list):
            raise TypeError(f"{path} must contain an array")
        return value
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def digest_path(root: Path, digest: str) -> Path:
    algorithm, value = digest.split(":", 1)
    path = root / "blobs" / algorithm / value
    if path.is_symlink():
        return path.resolve(strict=False)
    return path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def request_with_retries(
    session: requests.Session,
    url: str,
    *,
    attempts: int = 10,
    **kwargs: Any,
) -> requests.Response:
    errors = []
    for attempt in range(1, attempts + 1):
        delay = min(60, 2 ** min(attempt, 6))
        try:
            response = session.get(url, **kwargs)
        except requests.RequestException as error:
            errors.append(f"attempt {attempt}: {type(error).__name__}: {error}")
        else:
            if response.status_code not in {429, 500, 502, 503, 504}:
                return response
            retry_after = response.headers.get("Retry-After", "")
            try:
                delay = float(retry_after)
            except ValueError:
                delay = min(60, 2 ** min(attempt, 6))
            errors.append(
                f"attempt {attempt}: HTTP {response.status_code}, retry after {delay:.1f}s"
            )
            response.close()
        if attempt < attempts:
            time.sleep(min(60, max(1, delay)))
    raise RuntimeError(f"Request failed after {attempts} attempts: {url}: " + "; ".join(errors))


def registry_token(
    session: requests.Session,
    host: str,
    repo: str,
    *,
    attempts: int = 10,
) -> str:
    response = request_with_retries(
        session,
        f"https://{host}/openapi/v1/auth/token",
        attempts=attempts,
        params={"service": host, "scope": f"repository:{repo}:pull"},
        timeout=30,
    )
    response.raise_for_status()
    return response.json()["token"]


def registry_manifest(
    session: requests.Session,
    host: str,
    repo: str,
    tag: str,
) -> tuple[dict[str, Any], bytes]:
    token = registry_token(session, host, repo)
    response = request_with_retries(
        session,
        f"https://{host}/v2/{repo}/manifests/{tag}",
        headers={"Authorization": f"Bearer {token}", "Accept": ACCEPT},
        timeout=60,
    )
    response.raise_for_status()
    manifest = response.json()
    if "layers" not in manifest and manifest.get("manifests"):
        platform_manifest = next(
            item
            for item in manifest["manifests"]
            if item.get("platform", {}).get("architecture") == "amd64"
            and item.get("platform", {}).get("os") == "linux"
        )
        response = request_with_retries(
            session,
            f"https://{host}/v2/{repo}/manifests/{platform_manifest['digest']}",
            headers={"Authorization": f"Bearer {token}", "Accept": ACCEPT},
            timeout=60,
        )
        response.raise_for_status()
        manifest = response.json()
    return manifest, response.content


def signed_blob_url(
    session: requests.Session,
    host: str,
    repo: str,
    digest: str,
) -> str:
    token = registry_token(session, host, repo)
    response = request_with_retries(
        session,
        f"https://{host}/v2/{repo}/blobs/{digest}",
        headers={"Authorization": f"Bearer {token}"},
        allow_redirects=False,
        timeout=60,
    )
    if response.status_code not in (301, 302, 303, 307, 308):
        response.raise_for_status()
        url = response.url
        response.close()
        return url
    location = response.headers.get("location")
    response.close()
    if not location:
        raise RuntimeError(f"Blob redirect missing for {digest}")
    return location


def download_range(
    *,
    url_provider: Callable[[bool], str],
    digest: str,
    size: int,
    part_index: int,
    part_size: int,
    part_path: Path,
    attempts: int,
    timeout: float,
) -> None:
    start = part_index * part_size
    end = min(size - 1, start + part_size - 1)
    expected = end - start + 1
    if part_path.is_file() and part_path.stat().st_size == expected:
        return
    temporary = part_path.with_suffix(part_path.suffix + ".tmp")
    errors = []
    force_refresh = False
    for attempt in range(1, attempts + 1):
        try:
            url = url_provider(force_refresh)
            force_refresh = False
            with requests.get(
                url,
                headers={"Range": f"bytes={start}-{end}"},
                stream=True,
                timeout=timeout,
            ) as response:
                response.raise_for_status()
                if response.status_code != 206:
                    raise RuntimeError(f"Expected 206, got {response.status_code}")
                written = 0
                with temporary.open("wb") as handle:
                    for block in response.iter_content(1024 * 1024):
                        if not block:
                            continue
                        handle.write(block)
                        written += len(block)
                if written != expected:
                    raise RuntimeError(f"Range {start}-{end}: got {written}, expected {expected}")
            temporary.replace(part_path)
            return
        except requests.HTTPError as error:
            if error.response is not None and error.response.status_code in {401, 403}:
                force_refresh = True
            errors.append(f"attempt {attempt}: {type(error).__name__}: {error}")
            temporary.unlink(missing_ok=True)
            if attempt < attempts:
                time.sleep(min(2 * attempt, 10))
        except Exception as error:
            errors.append(f"attempt {attempt}: {type(error).__name__}: {error}")
            temporary.unlink(missing_ok=True)
            if attempt < attempts:
                time.sleep(min(2 * attempt, 10))
    raise RuntimeError(f"Failed blob {digest}: " + "; ".join(errors))


def download_blob(
    *,
    root: Path,
    session: requests.Session,
    host: str,
    repo: str,
    digest: str,
    size: int,
    workers: int,
    part_size: int,
    attempts: int,
    timeout: float,
) -> Path:
    target = digest_path(root, digest)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file() and target.stat().st_size == size:
        return target
    value = digest.split(":", 1)[1]
    parts_dir = target.parent / ".pull-tmp" / value
    parts_dir.mkdir(parents=True, exist_ok=True)
    url_lock = Lock()
    cached_url: dict[str, Any] = {"value": None, "created_at": 0.0}

    def url_provider(force_refresh: bool) -> str:
        with url_lock:
            now = time.monotonic()
            if (
                force_refresh
                or not cached_url["value"]
                or now - cached_url["created_at"] > 300
            ):
                cached_url["value"] = signed_blob_url(session, host, repo, digest)
                cached_url["created_at"] = now
            return str(cached_url["value"])

    part_count = (size + part_size - 1) // part_size
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [
            executor.submit(
                download_range,
                url_provider=url_provider,
                digest=digest,
                size=size,
                part_index=index,
                part_size=part_size,
                part_path=parts_dir / f"{index:06d}.part",
                attempts=attempts,
                timeout=timeout,
            )
            for index in range(part_count)
        ]
        for future in concurrent.futures.as_completed(futures):
            future.result()
    temporary = target.with_suffix(".tmp")
    with temporary.open("wb") as output:
        for index in range(part_count):
            with (parts_dir / f"{index:06d}.part").open("rb") as source:
                shutil.copyfileobj(source, output, length=8 * 1024 * 1024)
    if temporary.stat().st_size != size:
        raise RuntimeError(f"Blob size mismatch for {digest}")
    if sha256_file(temporary) != value:
        raise RuntimeError(f"SHA-256 mismatch for {digest}")
    temporary.replace(target)
    shutil.rmtree(parts_dir)
    return target


def put_blob(root: Path, data: bytes) -> tuple[str, int]:
    digest = "sha256:" + hashlib.sha256(data).hexdigest()
    target = digest_path(root, digest)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        temporary = target.with_suffix(".tmp")
        temporary.write_bytes(data)
        temporary.replace(target)
    return digest, len(data)


def normalize_oci_manifest(manifest: dict[str, Any]) -> tuple[dict[str, Any], bytes]:
    normalized = json.loads(json.dumps(manifest))
    normalized["mediaType"] = MEDIA_TYPE_MAP.get(
        normalized.get("mediaType", ""),
        normalized.get("mediaType", "application/vnd.oci.image.manifest.v1+json"),
    )
    config = normalized.get("config")
    if isinstance(config, dict):
        config["mediaType"] = MEDIA_TYPE_MAP.get(
            config.get("mediaType", ""),
            config.get("mediaType", "application/vnd.oci.image.config.v1+json"),
        )
    for layer in normalized.get("layers") or []:
        layer["mediaType"] = MEDIA_TYPE_MAP.get(
            layer.get("mediaType", ""),
            layer.get("mediaType", "application/vnd.oci.image.layer.v1.tar+gzip"),
        )
    data = json.dumps(
        normalized,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return normalized, data


def read_index(root: Path) -> dict[str, Any]:
    path = root / "index.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"schemaVersion": 2, "manifests": []}


def write_index(root: Path, index: dict[str, Any]) -> None:
    temporary = root / "index.json.tmp"
    temporary.write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    temporary.replace(root / "index.json")


def pull_one(
    *,
    root: Path,
    host: str,
    image: str,
    tag: str,
    local_tag: str,
    workers: int,
    part_mib: int,
    attempts: int,
    timeout: float,
) -> dict[str, Any]:
    repo = image.removeprefix("docker.io/").rsplit(":", 1)[0]
    session = requests.Session()
    manifest, manifest_bytes = registry_manifest(session, host, repo, tag)
    config_descriptor = manifest["config"]
    download_blob(
        root=root,
        session=session,
        host=host,
        repo=repo,
        digest=config_descriptor["digest"],
        size=int(config_descriptor["size"]),
        workers=workers,
        part_size=part_mib * 1024 * 1024,
        attempts=attempts,
        timeout=timeout,
    )
    for index, layer in enumerate(manifest.get("layers") or [], 1):
        print(
            f"  layer {index}/{len(manifest.get('layers') or [])} "
            f"{int(layer['size']) / 2**20:.1f}MiB {layer['digest'][:20]}",
            flush=True,
        )
        download_blob(
            root=root,
            session=session,
            host=host,
            repo=repo,
            digest=layer["digest"],
            size=int(layer["size"]),
            workers=workers,
            part_size=part_mib * 1024 * 1024,
            attempts=attempts,
            timeout=timeout,
        )
    manifest, normalized_manifest_bytes = normalize_oci_manifest(manifest)
    manifest_digest, manifest_size = put_blob(root, normalized_manifest_bytes)
    index = read_index(root)
    index["manifests"] = [
        item
        for item in index["manifests"]
        if item.get("annotations", {}).get("org.opencontainers.image.ref.name") != local_tag
    ]
    index["manifests"].append(
        {
            "mediaType": manifest.get("mediaType"),
            "digest": manifest_digest,
            "size": manifest_size,
            "annotations": {"org.opencontainers.image.ref.name": local_tag},
        }
    )
    write_index(root, index)
    return {
        "image": image,
        "repository": repo,
        "tag": tag,
        "local_tag": local_tag,
        "manifest_digest": manifest_digest,
        "layers": len(manifest.get("layers") or []),
        "compressed_bytes": sum(int(layer["size"]) for layer in manifest.get("layers") or []),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--registry-host", default="docker.1ms.run")
    parser.add_argument("--batch-index", type=int)
    parser.add_argument("--only", default="")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--part-mib", type=int, default=8)
    parser.add_argument("--attempts", type=int, default=6)
    parser.add_argument("--timeout", type=float, default=180)
    args = parser.parse_args()

    root = args.output.resolve()
    (root / "blobs" / "sha256").mkdir(parents=True, exist_ok=True)
    (root / "oci-layout").write_text('{"imageLayoutVersion":"1.0.0"}\n', encoding="utf-8")
    if not (root / "index.json").exists():
        write_index(root, {"schemaVersion": 2, "manifests": []})

    images = read_images(args.images)
    wanted = {value.strip() for value in args.only.split(",") if value.strip()}
    if args.batch_index:
        run_root = args.images.resolve().parent
        batches = json.loads((run_root / "prefetch-batches.json").read_text(encoding="utf-8"))
        wanted = set(batches[args.batch_index - 1]["record_ids"])
    if wanted:
        images = [row for row in images if row["record_id"] in wanted]

    state_path = root / "pull-state.json"
    state = json.loads(state_path.read_text()) if state_path.is_file() else {"completed": {}}
    for row in images:
        record_id = row["record_id"]
        if record_id in state["completed"]:
            print(f"skip {record_id}", flush=True)
            continue
        print(f"pull {record_id} {row['image_name']}", flush=True)
        result = pull_one(
            root=root,
            host=args.registry_host,
            image=row["image_name"],
            tag="latest",
            local_tag=record_id,
            workers=args.workers,
            part_mib=args.part_mib,
            attempts=args.attempts,
            timeout=args.timeout,
        )
        state["completed"][record_id] = result
        temporary = state_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
        temporary.replace(state_path)
        print(f"done {record_id}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
