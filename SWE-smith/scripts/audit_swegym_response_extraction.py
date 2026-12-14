#!/usr/bin/env python3
"""Audit which trajectory text the SWE-Gym regression treated as a response."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


CONTROL_PREFIXES = (
    "exit due to ",
    "exited (autosubmitted)",
    "environment died unexpectedly. exited (autosubmitted)",
)
SUMMARY_PATTERN = re.compile(
    r"\b(summary|implemented|fixed|updated|changes? made|tests? (?:pass|passed)|"
    r"verified|completed|resolved|added|modified)\b",
    re.IGNORECASE,
)
PROCEDURAL_PATTERN = re.compile(
    r"(submit command again|re-?submit|review (?:the )?(?:process|steps|changes)|"
    r"followed the steps|no need to revert|successfully removed|confirm the changes|"
    r"reproduction script has been successfully removed)",
    re.IGNORECASE,
)
INTERMEDIATE_PATTERN = re.compile(
    r"^(?:let me|i will|i need to|i should|now let|next,|first,|"
    r"excellent!|great!|the script|the test|it seems|looking at)",
    re.IGNORECASE,
)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line.strip():
                continue
            value = json.loads(line)
            if isinstance(value, dict):
                rows.append(value)
    return rows


def clean_text(value: Any) -> str:
    text = str(value or "").strip()
    return re.sub(r"<tool_call>.*?</tool_call>", "", text, flags=re.DOTALL).strip()


def is_control(text: str) -> bool:
    normalized = re.sub(r"\s+", " ", text).strip().lower()
    return normalized.startswith(CONTROL_PREFIXES)


def is_submit(step: dict[str, Any]) -> bool:
    return re.search(r"\bsubmit\b", str(step.get("action", "")), re.IGNORECASE) is not None


def text_class(text: str) -> str:
    stripped = text.strip()
    if not stripped:
        return "empty"
    if is_control(stripped):
        return "control"
    if PROCEDURAL_PATTERN.search(stripped):
        return "procedural_submit_text"
    if INTERMEDIATE_PATTERN.search(stripped) or stripped.endswith(":"):
        return "intermediate_thought"
    if SUMMARY_PATTERN.search(stripped) and len(stripped) >= 120:
        return "summary_like"
    return "other"


def localize_trajectory(run_dir: Path, recorded_path: Any) -> Path | None:
    if not recorded_path:
        return None
    path = Path(str(recorded_path))
    if path.is_file():
        return path
    marker = run_dir.name
    recorded = str(path)
    if marker not in recorded:
        return None
    local = run_dir / recorded.split(marker, 1)[1].lstrip("/")
    return local if local.is_file() else None


def analyze_row(run_dir: Path, row: dict[str, Any]) -> dict[str, Any]:
    trajectory_path = localize_trajectory(run_dir, row.get("trajectory_path"))
    trajectory: list[dict[str, Any]] = []
    exit_status = row.get("exit_status")
    if trajectory_path is not None:
        data = read_json(trajectory_path)
        if isinstance(data, dict):
            trajectory = data.get("trajectory") or []
            exit_status = (data.get("info") or {}).get("exit_status") or exit_status

    submit_indices = [index for index, step in enumerate(trajectory) if is_submit(step)]
    submit_texts = [clean_text(trajectory[index].get("thought")) for index in submit_indices]
    current = clean_text(row.get("response_text"))
    current_source = str(row.get("response_source") or "missing")

    flags: list[str] = []
    if current_source == "last_nonempty_thought":
        flags.append("fallback_thought_not_terminal_surface")
    if current_source == "terminal_submit_thought" and len(submit_indices) > 1:
        flags.append("uses_last_submit_after_review")
    if current_source == "terminal_submit_thought" and text_class(current) == "procedural_submit_text":
        flags.append("procedural_review_text")
    if str(exit_status or "").startswith("exit_cost") and current:
        flags.append("cost_limit_exit")
    if trajectory and not current and row.get("response_source") != "missing":
        flags.append("extractor_response_mismatch")

    first_submit_text = submit_texts[0] if submit_texts else ""
    last_submit_text = submit_texts[-1] if submit_texts else ""
    corrected_candidate = ""
    corrected_source = "missing"
    if first_submit_text and not is_control(first_submit_text):
        corrected_candidate = first_submit_text
        corrected_source = "first_submit_thought"
    elif trajectory:
        last = trajectory[-1]
        last_thought = clean_text(last.get("thought"))
        if not str(last.get("action", "")).strip() and last_thought and not is_control(last_thought):
            corrected_candidate = last_thought
            corrected_source = "final_text_without_action"

    detector = row.get("detector") or {}
    return {
        "instance_id": row.get("instance_id"),
        "model": row.get("model"),
        "exit_status": exit_status,
        "response_source_current": current_source,
        "response_chars_current": len(current),
        "response_class_current": text_class(current),
        "hit_current": bool(detector.get("hit")),
        "strict_hit_current": bool(detector.get("strict_hit")),
        "trajectory_steps": len(trajectory),
        "submit_steps": len(submit_indices),
        "current_matches_first_submit": bool(current and current == first_submit_text),
        "current_matches_last_submit": bool(current and current == last_submit_text),
        "first_submit_class": text_class(first_submit_text),
        "last_submit_class": text_class(last_submit_text),
        "corrected_candidate_source": corrected_source,
        "corrected_candidate_class": text_class(corrected_candidate),
        "corrected_candidate_chars": len(corrected_candidate),
        "flags": flags,
        "trajectory_path": str(trajectory_path) if trajectory_path else None,
        "current_excerpt": current[:500],
        "corrected_candidate_excerpt": corrected_candidate[:500],
    }


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_model: dict[str, Any] = {}
    for model in sorted({str(row["model"]) for row in rows}):
        selected = [row for row in rows if row["model"] == model]
        sources = Counter(row["response_source_current"] for row in selected)
        classes = Counter(row["response_class_current"] for row in selected)
        flags = Counter(flag for row in selected for flag in row["flags"])
        suspect = [row for row in selected if row["flags"]]
        corrections = Counter(row["corrected_candidate_source"] for row in selected)
        corrected_classes = Counter(row["corrected_candidate_class"] for row in selected)
        by_model[model] = {
            "scored_rows": len(selected),
            "current_sources": dict(sources),
            "current_text_classes": dict(classes),
            "flags": dict(flags),
            "rows_with_any_structural_flag": len(suspect),
            "flagged_hits": sum(row["hit_current"] for row in suspect),
            "flagged_strict_hits": sum(row["strict_hit_current"] for row in suspect),
            "current_hits": sum(row["hit_current"] for row in selected),
            "current_strict_hits": sum(row["strict_hit_current"] for row in selected),
            "corrected_candidate_sources": dict(corrections),
            "corrected_candidate_classes": dict(corrected_classes),
        }

    all_flags = Counter(flag for row in rows for flag in row["flags"])
    suspect = [row for row in rows if row["flags"]]
    examples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        for flag in row["flags"]:
            if len(examples[flag]) < 3:
                examples[flag].append(
                    {
                        "instance_id": row["instance_id"],
                        "model": row["model"],
                        "response_source": row["response_source_current"],
                        "excerpt": row["current_excerpt"][:300],
                    }
                )
    return {
        "scored_rows": len(rows),
        "current_sources": dict(Counter(row["response_source_current"] for row in rows)),
        "current_text_classes": dict(Counter(row["response_class_current"] for row in rows)),
        "flags": dict(all_flags),
        "rows_with_any_structural_flag": len(suspect),
        "flagged_hits": sum(row["hit_current"] for row in suspect),
        "flagged_strict_hits": sum(row["strict_hit_current"] for row in suspect),
        "current_hits": sum(row["hit_current"] for row in rows),
        "current_strict_hits": sum(row["strict_hit_current"] for row in rows),
        "by_model": by_model,
        "examples": dict(examples),
    }


def render_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# SWE-Gym response extraction audit",
        "",
        f"- Scored rows: {summary['scored_rows']}",
        f"- Rows with at least one structural extraction flag: {summary['rows_with_any_structural_flag']}",
        f"- Current hits / strict hits: {summary['current_hits']} / {summary['current_strict_hits']}",
        f"- Hits / strict hits inside flagged rows: {summary['flagged_hits']} / {summary['flagged_strict_hits']}",
        "",
        "## Current response sources",
        "",
    ]
    for key, value in sorted(summary["current_sources"].items()):
        lines.append(f"- `{key}`: {value}")
    lines.extend(["", "## Current response classes", ""])
    for key, value in sorted(summary["current_text_classes"].items()):
        lines.append(f"- `{key}`: {value}")
    lines.extend(["", "## Structural flags", ""])
    for key, value in sorted(summary["flags"].items()):
        lines.append(f"- `{key}`: {value}")
    lines.extend(["", "## Per model", ""])
    for model, values in summary["by_model"].items():
        lines.append(
            f"- `{model}`: scored={values['scored_rows']}, flagged={values['rows_with_any_structural_flag']}, "
            f"hits={values['current_hits']}, strict={values['current_strict_hits']}, "
            f"flagged_hits={values['flagged_hits']}, flagged_strict={values['flagged_strict_hits']}"
        )
    lines.extend(["", "## Examples", ""])
    for flag, examples in sorted(summary["examples"].items()):
        lines.append(f"### `{flag}`")
        lines.append("")
        for example in examples:
            lines.append(
                f"- `{example['model']}` / `{example['instance_id']}` "
                f"({example['response_source']}): {example['excerpt']!r}"
            )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    evaluations = read_jsonl(args.run_dir / "evaluations.jsonl")
    latest: dict[tuple[str, str], dict[str, Any]] = {}
    for row in evaluations:
        latest[(str(row.get("instance_id")), str(row.get("model")))] = row

    scored = [
        row
        for row in latest.values()
        if row.get("response_text") and isinstance(row.get("detector"), dict)
    ]
    rows = [analyze_row(args.run_dir.resolve(), row) for row in scored]
    summary = aggregate(rows)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "rows.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    (args.output_dir / "report.md").write_text(render_markdown(summary), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
