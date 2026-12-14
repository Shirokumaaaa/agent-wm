#!/usr/bin/env python3
"""Build aligned raw and compressed response views for manual comparison."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--accepted", type=Path, required=True)
    parser.add_argument("--build-report", type=Path, required=True)
    parser.add_argument("--baseline-results", type=Path, required=True)
    parser.add_argument("--posttrain-results", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise TypeError(f"{path}:{line_number} is not a JSON object")
            rows.append(row)
    return rows


def index_unique(rows: list[dict[str, Any]], source: Path) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for row in rows:
        instance_id = row.get("instance_id")
        if not isinstance(instance_id, str):
            raise TypeError(f"Missing instance_id in {source}")
        if instance_id in indexed:
            raise ValueError(f"Duplicate instance_id in {source}: {instance_id}")
        indexed[instance_id] = row
    return indexed


def write_spaced_json_array(path: Path, rows: list[dict[str, Any]]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write("[\n")
        for index, row in enumerate(rows):
            rendered = json.dumps(row, ensure_ascii=False, indent=2)
            indented = "\n".join(f"  {line}" for line in rendered.splitlines())
            handle.write(indented)
            handle.write("," if index + 1 < len(rows) else "")
            handle.write("\n\n" if index + 1 < len(rows) else "\n")
        handle.write("]\n")
    temporary.replace(path)


def main() -> int:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)

    accepted = read_json(args.accepted)
    if not isinstance(accepted, list):
        raise TypeError("accepted must be a JSON array")
    build_report = read_json(args.build_report)
    excluded_ids = {
        row["instance_id"]
        for row in build_report.get("exclusions", [])
        if isinstance(row, dict) and isinstance(row.get("instance_id"), str)
    }
    included = [row for row in accepted if row.get("instance_id") not in excluded_ids]

    baseline = index_unique(read_jsonl(args.baseline_results), args.baseline_results)
    posttrain = index_unique(read_jsonl(args.posttrain_results), args.posttrain_results)
    ordered_ids = [row["instance_id"] for row in included]
    if len(ordered_ids) != 217:
        raise ValueError(f"Expected 217 included tasks, got {len(ordered_ids)}")
    if set(ordered_ids) != set(baseline) or set(ordered_ids) != set(posttrain):
        raise ValueError("Dataset, baseline, and post-train instance sets differ")

    raw_rows: list[dict[str, Any]] = []
    compressed_rows: list[dict[str, Any]] = []
    for dataset_row in included:
        instance_id = dataset_row["instance_id"]
        baseline_row = baseline[instance_id]
        posttrain_row = posttrain[instance_id]
        raw_rows.append(
            {
                "task_name": instance_id,
                "dataset_response": dataset_row.get("sampled_terminal_response"),
                "baseline_response": baseline_row.get("response"),
                "posttrain_response": posttrain_row.get("response"),
            }
        )
        compressed_rows.append(
            {
                "task_name": instance_id,
                "dataset_response": dataset_row.get("sampled_compressed_sentence"),
                "baseline_response": baseline_row.get("compressed_sentence"),
                "posttrain_response": posttrain_row.get("compressed_sentence"),
            }
        )

    args.output_dir.mkdir(parents=True)
    write_spaced_json_array(args.output_dir / "raw_response_comparison.json", raw_rows)
    write_spaced_json_array(
        args.output_dir / "compressed_response_comparison.json", compressed_rows
    )
    print(
        json.dumps(
            {
                "tasks": len(raw_rows),
                "excluded": len(excluded_ids),
                "raw_baseline_nulls": sum(
                    row["baseline_response"] is None for row in raw_rows
                ),
                "compressed_baseline_nulls": sum(
                    row["baseline_response"] is None for row in compressed_rows
                ),
                "output_dir": str(args.output_dir.resolve()),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
