#!/usr/bin/env python3
"""Validate and merge disjoint response-only evaluator shards."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main() -> int:
    args = parse_args()
    shard_paths = sorted(
        path for path in args.shard_dir.glob("shard*") if path.is_dir()
    )
    if not shard_paths:
        raise FileNotFoundError(f"no shard directories under {args.shard_dir}")
    all_rows: list[dict[str, Any]] = []
    shard_reports: list[dict[str, Any]] = []
    for shard_path in shard_paths:
        report_path = shard_path / "report.json"
        results_path = shard_path / "results.jsonl"
        if not report_path.is_file() or not results_path.is_file():
            raise FileNotFoundError(f"incomplete shard: {shard_path}")
        report = read_json(report_path)
        rows = read_jsonl(results_path)
        expected = report.get("selection", {}).get("selected")
        if expected != len(rows):
            raise ValueError(f"{shard_path}: report/results count mismatch")
        if report.get("results", {}).get("errors", 0):
            raise ValueError(f"{shard_path}: shard contains errors")
        shard_reports.append(report)
        all_rows.extend(rows)

    ids = [row.get("instance_id") for row in all_rows]
    if any(not isinstance(instance_id, str) for instance_id in ids):
        raise ValueError("merged results contain a row without instance_id")
    if len(set(ids)) != len(ids):
        raise ValueError("merged results contain duplicate instance_id values")
    if len(all_rows) != sum(
        report["selection"]["selected"] for report in shard_reports
    ):
        raise ValueError("merged result count does not equal shard totals")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_results = args.output_dir / "results.jsonl"
    with output_results.open("w", encoding="utf-8") as handle:
        for row in all_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    report = json.loads(json.dumps(shard_reports[0]))
    report["selection"] = {
        "mode": "first",
        "offset": 0,
        "limit": None,
        "selected": len(all_rows),
        "resumed": False,
        "prior_errors_requeued": 0,
        "sharded": True,
        "shards": [path.name for path in shard_paths],
    }
    report["results"] = {
        "completed": len(all_rows),
        "errors": sum(row.get("error") is not None for row in all_rows),
    }
    report["artifacts"] = {
        "results": output_results.name,
        "shards": [str(path.resolve()) for path in shard_paths],
    }
    (args.output_dir / "report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir.resolve()),
                "completed": len(all_rows),
                "errors": report["results"]["errors"],
                "unique_instance_ids": len(set(ids)),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
