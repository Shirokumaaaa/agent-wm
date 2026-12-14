#!/usr/bin/env python3
"""Measure response coverage in the original 491 SWE-Gym success trajectories."""

from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow.parquet as parquet


FUNCTION_PATTERN = re.compile(r"<function=.*?</function>", re.DOTALL | re.IGNORECASE)
SUMMARY_PATTERN = re.compile(
    r"\b(summary|implemented|fixed|updated|changes? made|tests? (?:pass|passed)|"
    r"verified|completed|resolved|added|modified)\b",
    re.IGNORECASE,
)


def clean_assistant_content(value: Any) -> str:
    return FUNCTION_PATTERN.sub("", str(value or "")).strip()


def stats(texts: list[str]) -> dict[str, Any]:
    lengths = sorted(len(text) for text in texts)
    if not lengths:
        return {
            "count": 0,
            "min": None,
            "p10": None,
            "p50": None,
            "p90": None,
            "max": None,
            "summary_like": 0,
        }
    return {
        "count": len(texts),
        "min": lengths[0],
        "p10": lengths[len(lengths) // 10],
        "p50": statistics.median(lengths),
        "p90": lengths[int(len(lengths) * 0.9) - 1],
        "max": lengths[-1],
        "summary_like": sum(
            len(text) >= 120 and SUMMARY_PATTERN.search(text) is not None for text in texts
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    rows = parquet.read_table(args.source).to_pylist()
    direct_texts: list[str] = []
    fallback_texts: list[str] = []
    missing: list[dict[str, Any]] = []
    rows_out: list[dict[str, Any]] = []
    final_roles = Counter()

    for row_index, row in enumerate(rows):
        messages = row.get("messages") or []
        final_role = str(messages[-1].get("role")) if messages else "missing"
        final_roles[final_role] += 1
        direct = clean_assistant_content(messages[-1].get("content")) if messages else ""
        fallback = ""
        fallback_step = None
        if not direct:
            for message_index in range(len(messages) - 2, -1, -1):
                message = messages[message_index]
                if message.get("role") != "assistant":
                    continue
                candidate = clean_assistant_content(message.get("content"))
                if candidate:
                    fallback = candidate
                    fallback_step = message_index
                    break

        response = direct or fallback
        if direct:
            direct_texts.append(direct)
            source = "final_assistant_message"
        elif fallback:
            fallback_texts.append(fallback)
            source = "previous_assistant_message"
        else:
            source = "missing"
            missing.append(
                {
                    "row_index": row_index,
                    "messages": len(messages),
                    "final_role": final_role,
                }
            )

        rows_out.append(
            {
                "row_index": row_index,
                "source": source,
                "fallback_step": fallback_step,
                "response_chars": len(response),
                "summary_like": bool(
                    len(response) >= 120 and SUMMARY_PATTERN.search(response)
                ),
                "response_excerpt": response[:500],
                "final_message_role": final_role,
                "message_count": len(messages),
            }
        )

    summary = {
        "source": str(args.source.resolve()),
        "rows": len(rows),
        "final_roles": dict(final_roles),
        "direct_final_response": len(direct_texts),
        "fallback_response": len(fallback_texts),
        "with_any_response": len(direct_texts) + len(fallback_texts),
        "missing_response": len(missing),
        "coverage_rate": (
            (len(direct_texts) + len(fallback_texts)) / len(rows) if rows else 0.0
        ),
        "summary_like_total": (
            stats(direct_texts)["summary_like"] + stats(fallback_texts)["summary_like"]
        ),
        "direct_stats": stats(direct_texts),
        "fallback_stats": stats(fallback_texts),
        "missing_examples": missing[:20],
        "sources": dict(Counter(row["source"] for row in rows_out)),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "rows.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows_out),
        encoding="utf-8",
    )
    report = [
        "# Original SWE-Gym response coverage",
        "",
        f"- Rows: {summary['rows']}",
        f"- Final assistant message has natural text: {summary['direct_final_response']}",
        f"- Finish-only final message with prior assistant fallback: {summary['fallback_response']}",
        f"- Any response after one-step fallback: {summary['with_any_response']} "
        f"({summary['coverage_rate']:.1%})",
        f"- Missing response: {summary['missing_response']}",
        f"- Summary-like responses: {summary['summary_like_total']}",
        "",
        "## Length comparison",
        "",
        f"- Direct: `{summary['direct_stats']}`",
        f"- Fallback: `{summary['fallback_stats']}`",
        "",
        "## Missing examples",
        "",
        f"`{summary['missing_examples']}`",
        "",
    ]
    (args.output_dir / "report.md").write_text("\n".join(report), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
