#!/usr/bin/env python3
"""Build SWE-agent file instances that point each task at its local unpacked rootfs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-index", type=Path, required=True)
    parser.add_argument("--rootfs-state", type=Path, required=True)
    parser.add_argument("--instances", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--only", default="")
    args = parser.parse_args()

    wanted = {value.strip() for value in args.only.split(",") if value.strip()}
    expected = json.loads(args.instances.read_text(encoding="utf-8"))
    expected_by_id = {row["instance_id"]: row for row in expected}
    rootfs_state = json.loads(args.rootfs_state.read_text(encoding="utf-8"))
    completed = rootfs_state["completed"]
    record_by_instance = {
        row["instance_id"]: row["record_id"] for row in expected
    }
    tasks: dict[str, dict[str, Any]] = {}

    parquet = pq.ParquetFile(args.task_index)
    for batch in parquet.iter_batches(
        batch_size=32,
        columns=["instance_id", "repo", "base_commit"],
    ):
        for row in batch.to_pylist():
            instance_id = row["instance_id"]
            if instance_id not in expected_by_id:
                continue
            record_id = record_by_instance[instance_id]
            if wanted and record_id not in wanted:
                continue
            if record_id not in completed:
                continue
            tasks[instance_id] = {
                "image_name": completed[record_id]["rootfs"],
                "problem_statement": None,
                "instance_id": instance_id,
                "repo_name": "testbed",
                "base_commit": row["base_commit"],
                "extra_fields": {
                    "repo": row["repo"],
                    "record_id": record_id,
                    "docker_image": expected_by_id[instance_id]["image_name"],
                },
            }

    candidates_path = args.instances.parent / "candidates.jsonl"
    with candidates_path.open(encoding="utf-8") as handle:
        for line in handle:
            candidate = json.loads(line)
            instance_id = candidate["instance_id"]
            if instance_id not in tasks:
                continue
            tasks[instance_id]["problem_statement"] = candidate["problem_statement"]

    output_rows = [task for task in tasks.values() if task["problem_statement"]]
    missing = sorted(set(record_by_instance.values()) - set(wanted) - set(completed))
    if missing:
        print(f"skipped {len(missing)} records without completed rootfs")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output_rows, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {len(output_rows)} rootfs instances to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
