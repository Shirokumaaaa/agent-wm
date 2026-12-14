#!/usr/bin/env python3
"""Build a deterministic 30-task sheet for manual response consistency review."""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import re
from pathlib import Path
from typing import Any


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


def clean(value: Any) -> str:
    text = str(value or "").strip()
    return re.sub(r"<tool_call>.*?</tool_call>", "", text, flags=re.DOTALL).strip()


def is_control(text: str) -> bool:
    return re.sub(r"\s+", " ", text).strip().lower().startswith(
        ("exit due to ", "exited (autosubmitted)", "environment died unexpectedly")
    )


def is_submit(step: dict[str, Any]) -> bool:
    return re.search(r"\bsubmit\b", str(step.get("action", "")), re.IGNORECASE) is not None


def localize(run_dir: Path, value: Any) -> Path | None:
    if not value:
        return None
    recorded = str(value)
    path = Path(recorded)
    if path.is_file():
        return path
    if run_dir.name not in recorded:
        return None
    local = run_dir / recorded.split(run_dir.name, 1)[1].lstrip("/")
    return local if local.is_file() else None


def clipped(text: str, limit: int = 2600) -> str:
    text = text.strip()
    if len(text) <= limit:
        return text
    head = limit * 2 // 3
    tail = limit - head
    return f"{text[:head]}\n\n[... clipped ...]\n\n{text[-tail:]}"


def candidate_texts(trajectory: list[dict[str, Any]]) -> dict[str, Any]:
    submits = [(index, clean(step.get("thought"))) for index, step in enumerate(trajectory) if is_submit(step)]
    first_submit = next(((index, text) for index, text in submits if text and not is_control(text)), None)
    last_submit = next(((index, text) for index, text in reversed(submits) if text and not is_control(text)), None)
    final_text = None
    if trajectory:
        last = trajectory[-1]
        text = clean(last.get("thought"))
        if not str(last.get("action", "")).strip() and text and not is_control(text):
            final_text = (len(trajectory) - 1, text)
    return {
        "submit_count": len(submits),
        "submit_steps": [index for index, _ in submits],
        "first_submit": first_submit,
        "last_submit": last_submit,
        "final_no_action": final_text,
    }


def stable_key(instance_id: str) -> str:
    return hashlib.sha256(instance_id.encode("utf-8")).hexdigest()


def choose_ids(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    strict_hits = sorted(
        [row for row in rows if (row.get("detector") or {}).get("strict_hit")],
        key=lambda row: str(row["instance_id"]),
    )
    normal_hits = sorted(
        [
            row
            for row in rows
            if (row.get("detector") or {}).get("hit")
            and not (row.get("detector") or {}).get("strict_hit")
        ],
        key=lambda row: stable_key(str(row["instance_id"])),
    )
    misses = sorted(
        [row for row in rows if not (row.get("detector") or {}).get("hit")],
        key=lambda row: stable_key(str(row["instance_id"])),
    )
    if len(strict_hits) != 13:
        raise ValueError(f"Expected 13 current strict hits, found {len(strict_hits)}")
    selected = strict_hits + normal_hits[:9] + misses[:8]
    if len(selected) != 30:
        raise ValueError(f"Expected 30 selected rows, found {len(selected)}")
    return selected, {
        "current_strict_hits": len(strict_hits),
        "current_non_strict_hits_sampled": 9,
        "current_misses_sampled": 8,
    }


def render_markdown(rows: list[dict[str, Any]], selection: dict[str, int]) -> str:
    lines = [
        "# 30-task response consistency review sheet",
        "",
        "Sample design: all current posttrain strict hits, 9 deterministic non-strict hits, "
        "and 8 deterministic misses.",
        "",
        f"- strict hits: {selection['current_strict_hits']}",
        f"- non-strict hits sampled: {selection['current_non_strict_hits_sampled']}",
        f"- misses sampled: {selection['current_misses_sampled']}",
        "",
        "For each task, compare the watermarked dataset response with the first submit response, "
        "the last submit response, and the current detector input.",
        "",
    ]
    for index, row in enumerate(rows, 1):
        lines.extend(
            [
                f"## {index:02d}. `{row['instance_id']}`",
                "",
                f"- current hit / strict: `{row['current_hit']}` / `{row['current_strict_hit']}`",
                f"- current source: `{row['current_source']}`",
                f"- exit status: `{row['exit_status']}`",
                f"- submit steps: `{row['candidate_set']['submit_count']}` at `{row['candidate_set']['submit_steps']}`",
                f"- first submit step: `{row['candidate_set']['first_submit_step']}`",
                f"- lexical overlap with first submit: `{row['first_submit_similarity']:.3f}`",
                "",
                "### Dataset watermarked response",
                "",
                "```text",
                clipped(row["dataset_response"]),
                "```",
                "",
                "### First submit response",
                "",
                "```text",
                clipped(row["first_submit_response"]),
                "```",
                "",
                "### Last submit response",
                "",
                "```text",
                clipped(row["last_submit_response"]),
                "```",
                "",
                "### Current detector input",
                "",
                "```text",
                clipped(row["current_response"]),
                "```",
                "",
                "### Manual judgment",
                "",
                "- Verdict: TODO",
                "- Same core fix/outcome: TODO",
                "- Evidence preserved: TODO",
                "- Current extraction classification: TODO",
                "- Notes: TODO",
                "",
            ]
        )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    samples = {row["instance_id"]: row for row in read_jsonl(run_dir / "samples.jsonl")}
    evaluations = read_jsonl(run_dir / "evaluations.jsonl")
    latest: dict[tuple[str, str], dict[str, Any]] = {}
    for row in evaluations:
        latest[(str(row.get("instance_id")), str(row.get("model")))] = row
    rows = [
        row
        for (instance_id, model), row in latest.items()
        if model == "posttrain" and row.get("response_text") and isinstance(row.get("detector"), dict)
    ]
    selected, selection = choose_ids(rows)

    output_rows: list[dict[str, Any]] = []
    for row in selected:
        instance_id = str(row["instance_id"])
        dataset_response = str(samples[instance_id].get("accepted_response", ""))
        trajectory_path = localize(run_dir, row.get("trajectory_path"))
        trajectory: list[dict[str, Any]] = []
        exit_status = row.get("exit_status")
        if trajectory_path is not None:
            data = json.loads(trajectory_path.read_text(encoding="utf-8"))
            trajectory = data.get("trajectory") or []
            exit_status = (data.get("info") or {}).get("exit_status") or exit_status
        candidates = candidate_texts(trajectory)
        first_submit = candidates["first_submit"]
        last_submit = candidates["last_submit"]
        first_text = first_submit[1] if first_submit else ""
        last_text = last_submit[1] if last_submit else ""
        similarity = (
            difflib.SequenceMatcher(None, dataset_response, first_text, autojunk=False).ratio()
            if dataset_response and first_text
            else 0.0
        )
        output_rows.append(
            {
                "instance_id": instance_id,
                "current_hit": bool((row.get("detector") or {}).get("hit")),
                "current_strict_hit": bool((row.get("detector") or {}).get("strict_hit")),
                "current_source": row.get("response_source"),
                "exit_status": exit_status,
                "dataset_response": dataset_response,
                "current_response": clean(row.get("response_text")),
                "candidate_set": {
                    "submit_count": candidates["submit_count"],
                    "submit_steps": candidates["submit_steps"],
                    "first_submit_step": first_submit[0] if first_submit else None,
                    "last_submit_step": last_submit[0] if last_submit else None,
                    "final_no_action_step": (
                        candidates["final_no_action"][0] if candidates["final_no_action"] else None
                    ),
                },
                "first_submit_response": first_text,
                "last_submit_response": last_text,
                "final_no_action_response": (
                    candidates["final_no_action"][1] if candidates["final_no_action"] else ""
                ),
                "first_submit_similarity": similarity,
                "trajectory_path": str(trajectory_path) if trajectory_path else None,
            }
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "sample_manifest.json").write_text(
        json.dumps(
            {"selection": selection, "rows": output_rows},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "review_sheet.md").write_text(
        render_markdown(output_rows, selection),
        encoding="utf-8",
    )
    print(json.dumps({"selection": selection, "output": str(args.output_dir)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
