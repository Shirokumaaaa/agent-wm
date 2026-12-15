from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import pyarrow as pa
import pyarrow.parquet as pq


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from build_swegym_v31_training_snapshot import (  # noqa: E402
    build_snapshot,
    replace_response,
)


def test_replace_response_preserves_finish_suffix():
    messages = [
        {"role": "assistant", "content": "Old summary\n\n<function=finish>\n</function>"}
    ]
    updated = replace_response(
        messages,
        span={"message_index": 0, "start": 0, "end": len("Old summary")},
        expected_response="Old summary",
        replacement="New watermarked summary.",
    )
    assert updated[0]["content"] == (
        "New watermarked summary.\n\n<function=finish>\n</function>"
    )
    assert messages[0]["content"].startswith("Old summary")


def test_replace_response_rejects_mismatched_span():
    with pytest.raises(ValueError, match="does not match"):
        replace_response(
            [{"role": "assistant", "content": "Actual response"}],
            span={"message_index": 0, "start": 0, "end": 14},
            expected_response="Expected response",
            replacement="Replacement",
        )


def test_build_snapshot_replaces_only_accepted_rows(tmp_path):
    rows = [
        {"messages": [{"role": "assistant", "content": "old zero"}]},
        {"messages": [{"role": "assistant", "content": "keep clean"}]},
        {"messages": [{"role": "assistant", "content": "old two\n<function=finish>"}]},
    ]
    source = tmp_path / "source.parquet"
    pq.write_table(pa.Table.from_pylist(rows), source)
    candidates = [
        {
            "record_id": "r0",
            "instance_id": "task-0",
            "source_row": 0,
            "response": "old zero",
            "response_span": {"message_index": 0, "start": 0, "end": 8},
            "messages": rows[0]["messages"],
        },
        {
            "record_id": "r2",
            "instance_id": "task-2",
            "source_row": 2,
            "response": "old two",
            "response_span": {"message_index": 0, "start": 0, "end": 7},
            "messages": rows[2]["messages"],
        },
    ]
    candidate_path = tmp_path / "candidates.jsonl"
    candidate_path.write_text(
        "".join(json.dumps(row) + "\n" for row in candidates),
        encoding="utf-8",
    )
    result_path = tmp_path / "results.jsonl"
    result_path.write_text(
        json.dumps(
            {
                "record_id": "r2",
                "instance_id": "task-2",
                "status": "constructed_hit",
                "margin_true": 0.05,
                "original_margin": -0.01,
                "fp_sel": 0.0,
                "salt": 3,
                "response": "new watermarked two",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    output = tmp_path / "train.parquet"
    replacements = tmp_path / "replacements.jsonl"
    summary_path = tmp_path / "summary.json"
    summary = build_snapshot(
        source_path=source,
        candidates_path=candidate_path,
        results_path=result_path,
        replacements_path=replacements,
        output_path=output,
        summary_path=summary_path,
    )
    merged = pq.read_table(output).to_pylist()
    assert merged[0] == rows[0]
    assert merged[1] == rows[1]
    assert merged[2]["messages"][0]["content"] == (
        "new watermarked two\n<function=finish>"
    )
    assert summary["source_rows"] == 3
    assert summary["watermarked_rows"] == 1
    assert summary["clean_rows"] == 2
    assert json.loads(replacements.read_text(encoding="utf-8"))["source_row"] == 2
