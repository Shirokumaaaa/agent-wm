#!/usr/bin/env python3
"""Audit terminal response availability across every SWE-Gym regression trajectory."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any


SUMMARY_PATTERN = re.compile(
    r"\b(summary|implemented|fixed|updated|changes? made|tests? (?:pass|passed)|"
    r"verified|completed|resolved|added|modified)\b",
    re.IGNORECASE,
)
PROCEDURAL_PATTERN = re.compile(
    r"(submit command again|re-?submit|review (?:the )?(?:process|steps|changes)|"
    r"followed the steps|no need to revert|successfully removed|confirm the changes)",
    re.IGNORECASE,
)


def clean(value: Any) -> str:
    text = str(value or "").strip()
    return re.sub(r"<tool_call>.*?</tool_call>", "", text, flags=re.DOTALL).strip()


def is_control(text: str) -> bool:
    normalized = re.sub(r"\s+", " ", text).strip().lower()
    return normalized.startswith(
        ("exit due to ", "exited (autosubmitted)", "environment died unexpectedly")
    )


def is_submit(step: dict[str, Any]) -> bool:
    return re.search(r"\bsubmit\b", str(step.get("action", "")), re.IGNORECASE) is not None


def classify_candidate(text: str) -> str:
    if not text:
        return "missing"
    if len(text) < 120:
        return "short"
    if PROCEDURAL_PATTERN.search(text):
        return "procedural"
    if SUMMARY_PATTERN.search(text):
        return "summary_like"
    return "other_nonempty"


def missing_reason(
    *,
    trajectory: list[dict[str, Any]],
    submit_count: int,
    candidate: str,
    exit_status: str,
) -> str:
    if candidate:
        return ""
    last_thought = clean(trajectory[-1].get("thought")) if trajectory else ""
    last_response = clean(trajectory[-1].get("response")) if trajectory else ""
    if submit_count and all(not clean(step.get("thought")) for step in trajectory if is_submit(step)):
        return "submit_without_natural_text"
    if "exit_cost" in str(exit_status) and (
        is_control(last_thought) or is_control(last_response)
    ):
        return "cost_limit_without_terminal_text"
    if trajectory and not str(trajectory[-1].get("action", "")).strip():
        return "empty_terminal_message"
    return "other_missing"


def analyze(path: Path, run_dir: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    trajectory = data.get("trajectory") or []
    info = data.get("info") or {}
    exit_status = str(info.get("exit_status") or "")
    submits = [(index, clean(step.get("thought"))) for index, step in enumerate(trajectory) if is_submit(step)]
    final_texts = [
        (index, clean(step.get("thought")))
        for index, step in enumerate(trajectory)
        if not str(step.get("action", "")).strip()
    ]
    first_submit = next(
        ((index, text) for index, text in submits if text and not is_control(text)),
        None,
    )
    final_no_action = next(
        ((index, text) for index, text in reversed(final_texts) if text and not is_control(text)),
        None,
    )
    candidate_source = "first_submit" if first_submit else "final_no_action" if final_no_action else "missing"
    candidate_step, candidate = first_submit or final_no_action or (None, "")
    model = path.relative_to(run_dir).parts[0]
    return {
        "instance_id": path.stem,
        "model": model,
        "trajectory_path": str(path),
        "steps": len(trajectory),
        "exit_status": exit_status,
        "submit_count": len(submits),
        "nonempty_submit_count": sum(bool(text) for _, text in submits),
        "candidate_source": candidate_source,
        "candidate_step": candidate_step,
        "candidate_chars": len(candidate),
        "candidate_class": classify_candidate(candidate),
        "has_terminal_response": bool(candidate),
        "has_summary_like_response": classify_candidate(candidate) == "summary_like",
        "missing_reason": missing_reason(
            trajectory=trajectory,
            submit_count=len(submits),
            candidate=candidate,
            exit_status=exit_status,
        ),
        "candidate_excerpt": candidate[:500],
        "last_thought_excerpt": clean(trajectory[-1].get("thought"))[:500] if trajectory else "",
        "last_action": str(trajectory[-1].get("action", "")) if trajectory else "",
    }


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_model: dict[str, Any] = {}
    for model in sorted({row["model"] for row in rows}):
        selected = [row for row in rows if row["model"] == model]
        by_model[model] = {
            "trajectories": len(selected),
            "has_terminal_response": sum(row["has_terminal_response"] for row in selected),
            "no_terminal_response": sum(not row["has_terminal_response"] for row in selected),
            "missing_rate": (
                sum(not row["has_terminal_response"] for row in selected) / len(selected)
            ),
            "summary_like_response": sum(row["has_summary_like_response"] for row in selected),
            "candidate_classes": dict(Counter(row["candidate_class"] for row in selected)),
            "exit_statuses": dict(Counter(row["exit_status"] for row in selected)),
            "submit_counts": dict(Counter(row["submit_count"] for row in selected)),
            "missing_reasons": dict(
                Counter(row["missing_reason"] for row in selected if row["missing_reason"])
            ),
        }
    return {
        "trajectories": len(rows),
        "has_terminal_response": sum(row["has_terminal_response"] for row in rows),
        "no_terminal_response": sum(not row["has_terminal_response"] for row in rows),
        "missing_rate": sum(not row["has_terminal_response"] for row in rows) / len(rows),
        "summary_like_response": sum(row["has_summary_like_response"] for row in rows),
        "candidate_classes": dict(Counter(row["candidate_class"] for row in rows)),
        "candidate_sources": dict(Counter(row["candidate_source"] for row in rows)),
        "exit_statuses": dict(Counter(row["exit_status"] for row in rows)),
        "submit_counts": dict(Counter(row["submit_count"] for row in rows)),
        "missing_reasons": dict(
            Counter(row["missing_reason"] for row in rows if row["missing_reason"])
        ),
        "by_model": by_model,
    }


def render(summary: dict[str, Any]) -> str:
    lines = [
        "# SWE-Gym all-trajectory response availability",
        "",
        f"- Trajectories: {summary['trajectories']}",
        f"- Has terminal natural-language response: {summary['has_terminal_response']}",
        f"- No terminal natural-language response: {summary['no_terminal_response']} "
        f"({summary['missing_rate']:.1%})",
        f"- Summary-like terminal response: {summary['summary_like_response']}",
        "",
        "## Missing reasons",
        "",
    ]
    for key, value in sorted(summary["missing_reasons"].items()):
        lines.append(f"- `{key}`: {value}")
    lines.extend(["", "## Per model", ""])
    for model, values in summary["by_model"].items():
        lines.append(
            f"- `{model}`: total={values['trajectories']}, present={values['has_terminal_response']}, "
            f"missing={values['no_terminal_response']} ({values['missing_rate']:.1%}), "
            f"summary_like={values['summary_like_response']}"
        )
        lines.append(f"  - missing reasons: `{values['missing_reasons']}`")
        lines.append(f"  - exit statuses: `{values['exit_statuses']}`")
    return "\n".join(lines).rstrip() + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    paths = sorted(run_dir.glob("*/*/*/*.traj"))
    rows = [analyze(path, run_dir) for path in paths]
    summary = aggregate(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "trajectories.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    (args.output_dir / "report.md").write_text(render(summary), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
