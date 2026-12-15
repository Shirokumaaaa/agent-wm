#!/usr/bin/env python3
"""Merge accepted v3.1 watermarked responses into the 491 SWE-Gym trajectories."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping

import pyarrow as pa
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[2]
WATERMARK_SRC = ROOT / "watermark-pipeline/src"
if str(WATERMARK_SRC) not in sys.path:
    sys.path.insert(0, str(WATERMARK_SRC))

from watermark_pipeline.core.runtime_config import env_relpath, load_repo_env  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"{path}:{line_number}: expected a JSON object")
        rows.append(value)
    return rows


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(
                json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
            )


def replace_response(
    messages: list[dict[str, Any]],
    *,
    span: Mapping[str, Any],
    expected_response: str,
    replacement: str,
) -> list[dict[str, Any]]:
    if not isinstance(span, Mapping):
        raise ValueError("response_span must be an object")
    message_index = span.get("message_index")
    start = span.get("start")
    end = span.get("end")
    for name, value in (
        ("message_index", message_index),
        ("start", start),
        ("end", end),
    ):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"response_span.{name} must be an integer")
    if not 0 <= message_index < len(messages):
        raise ValueError("response_span.message_index is out of range")
    if not 0 <= start < end:
        raise ValueError("response_span must have 0 <= start < end")
    if not replacement.strip():
        raise ValueError("replacement response must not be empty")
    message = messages[message_index]
    if message.get("role") != "assistant":
        raise ValueError("response_span must point to an assistant message")
    content = message.get("content")
    if not isinstance(content, str) or end > len(content):
        raise ValueError("response_span is out of range for message content")
    if content[start:end] != expected_response:
        raise ValueError("original response span does not match prepared candidate text")
    updated = [dict(item) for item in messages]
    updated[message_index]["content"] = (
        content[:start] + replacement + content[end:]
    )
    return updated


def build_snapshot(
    *,
    source_path: Path,
    candidates_path: Path,
    results_path: Path,
    replacements_path: Path,
    output_path: Path,
    summary_path: Path,
) -> dict[str, Any]:
    source_table = pq.read_table(source_path)
    if source_table.column_names != ["messages"]:
        raise ValueError(
            f"source parquet must contain only 'messages', got {source_table.column_names}"
        )
    original_rows = source_table.to_pylist()
    candidates = {row["record_id"]: row for row in _read_jsonl(candidates_path)}
    results = _read_jsonl(results_path)
    accepted = [
        row
        for row in results
        if row.get("status") in {"original_hit", "constructed_hit"}
    ]
    if not accepted:
        raise ValueError("v3.1 results contain no accepted watermarked responses")

    replacements: list[dict[str, Any]] = []
    seen_source_rows: set[int] = set()
    modified_rows = [dict(row) for row in original_rows]
    for result in accepted:
        record_id = str(result["record_id"])
        candidate = candidates.get(record_id)
        if candidate is None:
            raise ValueError(f"accepted result {record_id} is absent from candidates")
        if result.get("instance_id") != candidate.get("instance_id"):
            raise ValueError(f"{record_id}: instance_id differs from prepared candidate")
        if float(result.get("margin_true", 0.0)) < 0.04:
            raise ValueError(f"{record_id}: accepted margin is below 0.04")
        if float(result.get("fp_sel", 1.0)) > 0.03:
            raise ValueError(f"{record_id}: accepted result exceeds the FP gate")
        source_row = int(candidate["source_row"])
        if not 0 <= source_row < len(original_rows):
            raise ValueError(f"{record_id}: source_row {source_row} is out of range")
        if source_row in seen_source_rows:
            raise ValueError(f"multiple accepted results map to source row {source_row}")
        seen_source_rows.add(source_row)
        source_messages = original_rows[source_row]["messages"]
        if source_messages != candidate["messages"]:
            raise ValueError(f"{record_id}: source messages differ from prepared candidate")
        modified_rows[source_row]["messages"] = replace_response(
            source_messages,
            span=candidate["response_span"],
            expected_response=str(candidate["response"]),
            replacement=str(result["response"]),
        )
        replacements.append(
            {
                "source_row": source_row,
                "record_id": record_id,
                "instance_id": result["instance_id"],
                "status": result["status"],
                "margin_true": result["margin_true"],
                "original_margin": result["original_margin"],
                "salt": result.get("salt"),
                "fp_sel": result["fp_sel"],
                "response_span": candidate["response_span"],
                "constructed_response_characters": len(str(result["response"])),
            }
        )

    replacements.sort(key=lambda row: int(row["source_row"]))
    rebuilt = pa.Table.from_pylist(modified_rows, schema=source_table.schema)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = output_path.with_suffix(output_path.suffix + ".tmp")
    pq.write_table(rebuilt, temporary_output)
    temporary_output.replace(output_path)
    roundtrip = pq.read_table(output_path).to_pylist()
    if roundtrip != modified_rows:
        raise RuntimeError("written parquet does not match the in-memory snapshot")
    _write_jsonl(replacements_path, replacements)

    replacement_ids = {int(row["source_row"]) for row in replacements}
    unmatched = [
        int(row["source_row"])
        for row in replacements
        if original_rows[int(row["source_row"])] == roundtrip[int(row["source_row"])]
    ]
    if unmatched:
        raise RuntimeError(
            f"replacement did not modify source rows: {unmatched[:10]}"
        )
    summary = {
        "source": str(source_path.resolve()),
        "source_sha256": _sha256(source_path),
        "candidates": str(candidates_path.resolve()),
        "candidates_sha256": _sha256(candidates_path),
        "results": str(results_path.resolve()),
        "results_sha256": _sha256(results_path),
        "output": str(output_path.resolve()),
        "output_sha256": _sha256(output_path),
        "replacements": str(replacements_path.resolve()),
        "source_rows": len(original_rows),
        "watermarked_rows": len(replacements),
        "clean_rows": len(original_rows) - len(replacements),
        "watermark_ratio": len(replacements) / len(original_rows),
        "accepted_statuses": dict(
            Counter(str(row["status"]) for row in replacements)
        ),
        "margin_true": {
            "min": min(float(row["margin_true"]) for row in replacements),
            "mean": sum(float(row["margin_true"]) for row in replacements)
            / len(replacements),
            "max": max(float(row["margin_true"]) for row in replacements),
        },
        "replaced_source_rows": sorted(replacement_ids),
    }
    _write_json(summary_path, summary)
    return summary


def main() -> int:
    load_repo_env()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=env_relpath("SWEGYM_TRAJECTORIES_FILE"),
    )
    parser.add_argument(
        "--candidates",
        type=Path,
        default=env_relpath("SWEGYM_V31_CANDIDATES"),
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=env_relpath("SWEGYM_V31_OUTPUT_DIR") / "results.jsonl",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=env_relpath("SWEGYM_WATERMARKED_TRAINING_SOURCE"),
    )
    parser.add_argument(
        "--replacements",
        type=Path,
        default=env_relpath("SWEGYM_TRAINING_REPLACEMENTS"),
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=env_relpath("SWEGYM_TRAINING_SNAPSHOT_SUMMARY"),
    )
    args = parser.parse_args()
    result = build_snapshot(
        source_path=args.source,
        candidates_path=args.candidates,
        results_path=args.results,
        replacements_path=args.replacements,
        output_path=args.output,
        summary_path=args.summary,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
