#!/usr/bin/env python3
"""Safely release one unpacked ROOTFS while retaining its OCI image cache."""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path


def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def write_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def process_uses(path: Path) -> list[dict[str, object]]:
    needle = str(path)
    users = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            command = (
                (entry / "cmdline")
                .read_bytes()
                .replace(b"\0", b" ")
                .decode(errors="replace")
            )
        except OSError:
            continue
        if needle in command:
            users.append({"pid": int(entry.name), "command": command[:500]})
    return users


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rootfs-root", type=Path, required=True)
    parser.add_argument("--oci", type=Path, required=True)
    parser.add_argument("--record-id", required=True)
    args = parser.parse_args()

    rootfs_root = args.rootfs_root.resolve()
    oci = args.oci.resolve()
    record_id = args.record_id
    if not record_id or "/" in record_id or record_id in {".", ".."}:
        parser.error("--record-id must be one safe path component")
    state_path = rootfs_root / "materialize-state.json"
    state = read_json(state_path, {"completed": {}}) or {"completed": {}}
    entry = state["completed"].get(record_id)
    if not isinstance(entry, dict):
        parser.error(f"{record_id} is not an active materialized ROOTFS")
    pull_state = read_json(oci / "pull-state.json", {"completed": {}}) or {
        "completed": {}
    }
    if record_id not in pull_state["completed"]:
        parser.error(f"refusing to release {record_id}: its OCI cache is incomplete")

    guest_rootfs = Path(entry["rootfs"]).resolve()
    bundle = guest_rootfs.parent
    if bundle.parent != rootfs_root or bundle.name != record_id:
        parser.error(f"refusing unsafe ROOTFS path: {bundle}")
    users = process_uses(bundle)
    if users:
        details = "; ".join(
            f"PID {item['pid']}: {item['command']}" for item in users
        )
        parser.error(f"refusing to release {record_id}; ROOTFS is in use: {details}")

    shutil.rmtree(bundle)
    released_at = datetime.now(timezone.utc).isoformat()
    state["completed"].pop(record_id)
    state.setdefault("released", {})[record_id] = {
        **entry,
        "released_at": released_at,
        "recoverable_from_oci": True,
    }
    write_json(state_path, state)
    print(f"released {record_id}: {bundle}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
