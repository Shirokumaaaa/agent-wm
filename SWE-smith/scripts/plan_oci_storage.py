#!/usr/bin/env python3
"""Plan a split OCI blob store across local writable filesystems."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--estimate", type=Path, required=True)
    parser.add_argument("--oci", type=Path, required=True)
    parser.add_argument("--external-blobs", type=Path, required=True)
    parser.add_argument("--external-reserve-gib", type=float, default=15.0)
    parser.add_argument("--local-reserve-gib", type=float, default=35.0)
    args = parser.parse_args()

    estimate = json.loads(args.estimate.read_text(encoding="utf-8"))
    rows = estimate.get("rows") or []
    unique_layers: dict[str, int] = {}
    for row in rows:
        for digest, size, _media_type in row.get("layers") or []:
            unique_layers.setdefault(str(digest), int(size))

    oci = args.oci.resolve()
    local_blobs = oci / "blobs" / "sha256"
    external_blobs = args.external_blobs.resolve() / "sha256"
    local_blobs.mkdir(parents=True, exist_ok=True)
    external_blobs.mkdir(parents=True, exist_ok=True)

    existing: dict[str, int] = {}
    missing: list[tuple[str, int]] = []
    for digest, size in unique_layers.items():
        value = digest.split(":", 1)[1]
        local = local_blobs / value
        external = external_blobs / value
        if local.is_file() and local.stat().st_size == size:
            existing[digest] = size
        elif external.is_file() and external.stat().st_size == size:
            existing[digest] = size
        else:
            missing.append((digest, size))

    external_free = shutil.disk_usage(external_blobs).free
    local_free = shutil.disk_usage(local_blobs).free
    external_budget = max(
        0,
        external_free - int(args.external_reserve_gib * 1024**3),
    )
    local_budget = max(
        0,
        local_free - int(args.local_reserve_gib * 1024**3),
    )
    remaining_total = sum(size for _digest, size in missing)
    if external_budget + local_budget < remaining_total:
        raise RuntimeError(
            "insufficient split-storage capacity: "
            f"need {remaining_total / 1024**3:.1f} GiB, "
            f"have {external_budget / 1024**3:.1f} + "
            f"{local_budget / 1024**3:.1f} GiB"
        )

    external_planned = 0
    external_digests: list[str] = []
    local_planned = 0
    local_digests: list[str] = []
    for digest, size in sorted(missing, key=lambda item: (-item[1], item[0])):
        value = digest.split(":", 1)[1]
        local = local_blobs / value
        if existing.get(digest) == size:
            continue
        if external_planned + size <= external_budget:
            external = external_blobs / value
            if local.is_symlink():
                if local.resolve(strict=False) != external:
                    raise RuntimeError(f"conflicting blob symlink: {local}")
            elif local.exists():
                raise RuntimeError(f"unexpected local blob exists: {local}")
            else:
                local.symlink_to(external)
            external_planned += size
            external_digests.append(digest)
        elif local_planned + size <= local_budget:
            local_planned += size
            local_digests.append(digest)
        else:
            raise RuntimeError(f"could not place blob {digest} ({size} bytes)")

    manifest = {
        "oci": str(oci),
        "external_blobs": str(external_blobs),
        "external_reserve_gib": args.external_reserve_gib,
        "local_reserve_gib": args.local_reserve_gib,
        "existing_bytes": sum(existing.values()),
        "planned_external_bytes": external_planned,
        "planned_local_bytes": local_planned,
        "planned_external_layers": len(external_digests),
        "planned_local_layers": len(local_digests),
        "external_digests": external_digests,
        "local_digests": local_digests,
    }
    path = oci / "blob-storage-plan.json"
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
    print(
        f"existing {sum(existing.values()) / 1024**3:.2f} GiB; "
        f"plan external {external_planned / 1024**3:.2f} GiB, "
        f"local {local_planned / 1024**3:.2f} GiB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
