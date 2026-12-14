#!/usr/bin/env python3
"""Materialize completed local OCI pulls as persistent, directly bootable rootfs trees."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import stat
import subprocess
from pathlib import Path
from typing import Any


def read_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def prepare_rootfs_runtime_files(rootfs: Path) -> list[str]:
    """Provide the small host-independent subset Docker normally injects."""
    warnings = []
    devices = {
        "null": (1, 3),
        "zero": (1, 5),
        "full": (1, 7),
        "random": (1, 8),
        "urandom": (1, 9),
        "tty": (5, 0),
    }
    dev = rootfs / "dev"
    dev.mkdir(parents=True, exist_ok=True)
    for name, (major, minor) in devices.items():
        path = dev / name
        if path.exists():
            continue
        try:
            os.mknod(path, stat.S_IFCHR | 0o666, os.makedev(major, minor))
            path.chmod(0o666)
        except OSError as error:
            warnings.append(f"could not create /dev/{name}: {error}")
    symlinks = {
        "fd": "/proc/self/fd",
        "stdin": "/proc/self/fd/0",
        "stdout": "/proc/self/fd/1",
        "stderr": "/proc/self/fd/2",
    }
    for name, target in symlinks.items():
        path = dev / name
        if not path.exists() and not path.is_symlink():
            path.symlink_to(target)
    for name in ("resolv.conf", "hosts"):
        source = Path("/etc") / name
        target = rootfs / "etc" / name
        if source.is_file() and (not target.exists() or target.stat().st_size == 0):
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
    return warnings


def normalize_manifest(root: Path, local_tag: str) -> None:
    index_path = root / "index.json"
    index = read_json(index_path)
    descriptor = next(
        item
        for item in index["manifests"]
        if item.get("annotations", {}).get("org.opencontainers.image.ref.name")
        == local_tag
    )
    if descriptor["mediaType"] == "application/vnd.oci.image.manifest.v1+json":
        return
    digest = descriptor["digest"].split(":", 1)[1]
    manifest_path = root / "blobs" / "sha256" / digest
    manifest = read_json(manifest_path)
    media_type_map = {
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
    manifest["mediaType"] = media_type_map[manifest["mediaType"]]
    manifest["config"]["mediaType"] = media_type_map[manifest["config"]["mediaType"]]
    for layer in manifest.get("layers") or []:
        layer["mediaType"] = media_type_map[layer["mediaType"]]
    data = json.dumps(
        manifest,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    new_digest = "sha256:" + hashlib.sha256(data).hexdigest()
    (root / "blobs" / "sha256" / new_digest.split(":", 1)[1]).write_bytes(data)
    descriptor["mediaType"] = "application/vnd.oci.image.manifest.v1+json"
    descriptor["digest"] = new_digest
    descriptor["size"] = len(data)
    write_json(index_path, index)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oci", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--only", default="")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-active", type=int, default=1)
    args = parser.parse_args()

    oci = args.oci.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    state_path = output / "materialize-state.json"
    state = read_json(state_path, {"completed": {}}) or {"completed": {}}
    if args.max_active < 1:
        parser.error("--max-active must be positive")
    pull_state = read_json(oci / "pull-state.json", {"completed": {}}) or {
        "completed": {}
    }
    raw_images = json.loads(args.images.read_text(encoding="utf-8"))
    wanted = {value.strip() for value in args.only.split(",") if value.strip()}
    if wanted:
        raw_images = [row for row in raw_images if row["record_id"] in wanted]
    if args.limit is not None:
        if args.limit < 1:
            parser.error("--limit must be positive")
        raw_images = raw_images[: args.limit]
    if len(state["completed"]) >= args.max_active:
        active = ", ".join(sorted(state["completed"]))
        raise RuntimeError(
            f"active ROOTFS limit is {args.max_active}; release an existing rootfs first: {active}"
        )

    for row in raw_images:
        record_id = row["record_id"]
        if record_id in state["completed"]:
            print(f"skip {record_id}", flush=True)
            continue
        if record_id not in pull_state["completed"]:
            raise RuntimeError(f"OCI pull is incomplete for {record_id}")
        target = output / record_id
        if target.exists():
            raise RuntimeError(
                f"target already exists but is not marked complete: {target}"
            )
        if len(state["completed"]) >= args.max_active:
            raise RuntimeError(
                f"active ROOTFS limit is {args.max_active}; "
                f"cannot materialize another image: {record_id}"
            )
        print(f"unpack {record_id} -> {target}", flush=True)
        normalize_manifest(oci, record_id)
        completed = subprocess.run(
            [
                "umoci",
                "unpack",
                "--image",
                f"{oci}:{record_id}",
                str(target),
            ],
            text=True,
            check=False,
        )
        if completed.returncode != 0:
            raise RuntimeError(f"umoci failed for {record_id}: {completed.returncode}")
        rootfs = target / "rootfs"
        if not (rootfs / "bin" / "sh").exists() and not (
            rootfs / "usr" / "bin" / "env"
        ).exists():
            raise RuntimeError(f"unpacked image has no usable shell: {rootfs}")
        warnings = prepare_rootfs_runtime_files(rootfs)
        for message in warnings:
            print(f"warning {record_id}: {message}", flush=True)
        state["completed"][record_id] = {
            "rootfs": str(rootfs),
            "docker_image": row["image_name"],
            "runtime_file_warnings": warnings,
        }
        write_json(state_path, state)
        print(f"done {record_id}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
