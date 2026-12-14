#!/usr/bin/env python3
"""Aggregate the two train_design.md response/trajectory views.

The report deliberately contains only counts, lengths, similarity scores and
structural distributions.  It does not copy responses, SROs, watermark keys or
raw commands into the output artifact.
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import re
import statistics
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-comparison", type=Path, required=True)
    parser.add_argument("--compressed-comparison", type=Path, required=True)
    parser.add_argument("--trajectory-features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def normalize(value: Any) -> str:
    if value is None:
        return ""
    text = unicodedata.normalize("NFKC", str(value)).casefold()
    return re.sub(r"\s+", " ", text).strip()


def numeric_summary(values: Iterable[float | int]) -> dict[str, float | int | None]:
    values = list(values)
    if not values:
        return {"count": 0, "min": None, "median": None, "mean": None, "max": None}
    return {
        "count": len(values),
        "min": min(values),
        "median": statistics.median(values),
        "mean": round(statistics.mean(values), 6),
        "max": max(values),
    }


def counter_summary(values: Iterable[Any], *, limit: int | None = None) -> dict[str, int]:
    counts = Counter(str(value) for value in values)
    pairs = counts.most_common(limit)
    return {key: count for key, count in pairs}


def pair_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    fields = ("dataset_response", "baseline_response", "posttrain_response")
    normalized = {
        field: [normalize(row.get(field)) for row in rows] for field in fields
    }
    result: dict[str, Any] = {"rows": len(rows), "missing": {}}
    for field in fields:
        values = normalized[field]
        result["missing"][field] = sum(not value for value in values)
        result[f"{field}_chars"] = numeric_summary(
            len(str(row.get(field) or "")) for row in rows
        )

    pairs = (
        ("dataset_vs_baseline", "dataset_response", "baseline_response"),
        ("dataset_vs_posttrain", "dataset_response", "posttrain_response"),
        ("baseline_vs_posttrain", "baseline_response", "posttrain_response"),
    )
    for name, left, right in pairs:
        exact = 0
        contains = 0
        ratios: list[float] = []
        comparable = 0
        for left_value, right_value in zip(normalized[left], normalized[right], strict=True):
            if left_value and right_value:
                comparable += 1
                exact += left_value == right_value
                contains += left_value in right_value
                ratios.append(difflib.SequenceMatcher(None, left_value, right_value).ratio())
        result[name] = {
            "exact_normalized": exact,
            "exact_rate_all": exact / len(rows) if rows else None,
            "contains_left_in_right": contains,
            "contains_rate_all": contains / len(rows) if rows else None,
            "comparable_nonempty": comparable,
            "sequence_match_ratio": numeric_summary(ratios),
        }

    markers = ("Human:", "<tool_call>", "<think>", "uploaded_files", "<observation>")
    result["raw_marker_presence"] = {
        marker: sum(marker in str(row.get("baseline_response") or "") for row in rows)
        for marker in markers
    }
    result["posttrain_raw_marker_presence"] = {
        marker: sum(marker in str(row.get("posttrain_response") or "") for row in rows)
        for marker in markers
    }
    return result


def trajectory_metrics(payload: dict[str, Any]) -> dict[str, Any]:
    rows = [row for row in payload.get("rows", []) if row.get("included")]
    tool_sequences = [tuple(row.get("tool_sequence") or ()) for row in rows]
    first_tools = [sequence[0] for sequence in tool_sequences if sequence]
    last_tools = [sequence[-1] for sequence in tool_sequences if sequence]
    all_have_submit = sum("submit" in sequence for sequence in tool_sequences)
    all_end_submit = sum(sequence and sequence[-1] == "submit" for sequence in tool_sequences)
    all_have_bash = sum("bash" in sequence for sequence in tool_sequences)
    all_have_editor = sum("str_replace_editor" in sequence for sequence in tool_sequences)
    return {
        "source_counts": payload.get("counts", {}),
        "cutoff_len": payload.get("cutoff_len"),
        "token_lengths": payload.get("token_lengths", {}),
        "included_rows": len(rows),
        "repositories": counter_summary(row.get("repository") for row in rows),
        "generators": counter_summary(row.get("generator") for row in rows),
        "trajectory_steps": numeric_summary(row.get("trajectory_steps", 0) for row in rows),
        "message_count": numeric_summary(row.get("message_count", 0) for row in rows),
        "assistant_turns": numeric_summary(row.get("assistant_turns", 0) for row in rows),
        "observation_turns": numeric_summary(row.get("observation_turns", 0) for row in rows),
        "tool_call_count": numeric_summary(row.get("tool_call_count", 0) for row in rows),
        "prompt_tokens": numeric_summary(row.get("prompt_tokens", 0) for row in rows),
        "label_tokens": numeric_summary(row.get("label_tokens", 0) for row in rows),
        "tool_sequence_unique": len(set(tool_sequences)),
        "first_tool": counter_summary(first_tools),
        "last_tool": counter_summary(last_tools),
        "invariants": {
            "has_submit": all_have_submit,
            "ends_with_submit": all_end_submit,
            "has_bash": all_have_bash,
            "has_str_replace_editor": all_have_editor,
        },
        "submit_count": numeric_summary(row.get("submit_count", 0) for row in rows),
        "role_pattern_unique": len({row.get("role_pattern") for row in rows}),
        "bash_command_heads": counter_summary(
            head
            for row in rows
            for head in (row.get("bash_command_heads") or [])
        ),
        "editor_commands": counter_summary(
            command
            for row in rows
            for command in (row.get("editor_commands") or [])
        ),
    }


def main() -> int:
    args = parse_args()
    raw = read_json(args.raw_comparison)
    compressed = read_json(args.compressed_comparison)
    features = read_json(args.trajectory_features)
    if not isinstance(raw, list) or not isinstance(compressed, list):
        raise TypeError("comparison artifacts must contain JSON lists")
    raw_by_task = {row["task_name"]: row for row in raw}
    compressed_by_task = {row["task_name"]: row for row in compressed}
    common = sorted(set(raw_by_task) & set(compressed_by_task))
    if len(common) != len(raw) or len(common) != len(compressed):
        raise ValueError("raw and compressed views do not have the same task set")
    combined = [
        {
            **raw_by_task[task_name],
            "compressed_dataset_response": compressed_by_task[task_name].get(
                "dataset_response"
            ),
            "compressed_baseline_response": compressed_by_task[task_name].get(
                "baseline_response"
            ),
            "compressed_posttrain_response": compressed_by_task[task_name].get(
                "posttrain_response"
            ),
        }
        for task_name in common
    ]
    compressed_rows = [
        {
            "task_name": task_name,
            "dataset_response": compressed_by_task[task_name].get("dataset_response"),
            "baseline_response": compressed_by_task[task_name].get("baseline_response"),
            "posttrain_response": compressed_by_task[task_name].get("posttrain_response"),
        }
        for task_name in common
    ]
    report = {
        "schema_version": 1,
        "definition": "train_design_view_aggregate_metrics",
        "sources": {
            "raw_comparison": {
                "path": str(args.raw_comparison.resolve()),
                "sha256": sha256_file(args.raw_comparison),
            },
            "compressed_comparison": {
                "path": str(args.compressed_comparison.resolve()),
                "sha256": sha256_file(args.compressed_comparison),
            },
            "trajectory_features": {
                "path": str(args.trajectory_features.resolve()),
                "sha256": sha256_file(args.trajectory_features),
            },
        },
        "response_views": {
            "raw": pair_metrics(combined),
            "compressed": pair_metrics(compressed_rows),
        },
        "second_view_structure": trajectory_metrics(features),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({"output": str(args.output), "rows": len(common)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
