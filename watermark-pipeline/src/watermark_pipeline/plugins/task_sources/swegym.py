from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from ...core.semantic_records import write_jsonl_new


PROBLEM = re.compile(r"<pr_description>(.*?)</pr_description>", re.DOTALL)
FINISH_SUFFIX = re.compile(r"<function=finish>\s*</function>\s*$", re.IGNORECASE)
TOOL_MARKUP = re.compile(r"<\s*/?\s*(?:function|tool_call)\b", re.IGNORECASE)


def _normalize_problem(problem: str) -> str:
    return " ".join(problem.split())


def _task_ids_by_problem(tasks: list[dict[str, Any]]) -> dict[str, set[str]]:
    index: dict[str, set[str]] = defaultdict(set)
    for task in tasks:
        statement, task_id = task["problem_statement"], task["instance_id"]
        if isinstance(statement, str) and statement.strip() and isinstance(task_id, str) and task_id:
            index[_normalize_problem(statement)].add(task_id)
    return index


def _validate_messages(messages: Any, source_row: int) -> None:
    if not isinstance(messages, list) or not messages or any(
        not isinstance(message, dict)
        or not isinstance(message.get("role"), str)
        or not isinstance(message.get("content"), str)
        for message in messages
    ):
        raise ValueError(f"SWE-Gym row {source_row} must contain role/content messages")


def _final_response(messages: list[dict[str, str]]) -> tuple[dict[str, int] | None, str]:
    last = len(messages) - 1
    if messages[last]["role"] != "assistant":
        return None, "missing_terminal_assistant"
    if FINISH_SUFFIX.fullmatch(messages[last]["content"].strip()):
        last = next(
            (index for index in range(last - 1, -1, -1) if messages[index]["role"] == "assistant"),
            -1,
        )
    if last < 0:
        return None, "missing_summary_before_finish"
    content = messages[last]["content"]
    finish = FINISH_SUFFIX.search(content)
    prefix = content[:finish.start()] if finish else content
    start = len(prefix) - len(prefix.lstrip())
    end = len(prefix.rstrip())
    if start >= end:
        return None, "empty_final_response"
    if TOOL_MARKUP.search(prefix):
        return None, "contains_tool_markup"
    return {"message_index": last, "start": start, "end": end}, "candidate"


def prepare_swegym(trajectories: Path, task_index: Path, output_dir: Path) -> dict[str, Any]:
    import pyarrow.parquet as pq

    trajectories = trajectories.expanduser().resolve()
    task_index = task_index.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")

    tasks = pq.read_table(task_index, columns=["instance_id", "problem_statement"])
    task_ids_by_problem = _task_ids_by_problem(tasks.to_pylist())
    parquet = pq.ParquetFile(trajectories)
    audit: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    statuses: Counter[str] = Counter()
    reasons: Counter[str] = Counter()
    source_row = 0
    for batch in parquet.iter_batches(columns=["messages"]):
        for messages in batch.column(0).to_pylist():
            _validate_messages(messages, source_row)
            first_user = next((msg["content"] for msg in messages if msg["role"] == "user"), "")
            problem_match = PROBLEM.search(first_user)
            problem = problem_match.group(1).strip() if problem_match else ""
            ids = sorted(task_ids_by_problem.get(_normalize_problem(problem), ()))
            status = "matched" if len(ids) == 1 else "ambiguous" if ids else "unmatched"
            statuses[status] += 1
            span, reason = _final_response(messages)
            reasons[reason] += 1
            record_id = f"swegym-{source_row:04d}"
            audit.append({
                "record_id": record_id,
                "source_row": source_row,
                "task_match_status": status,
                "candidate_instance_ids": ids,
                "response_status": reason,
                "response_span": span,
            })
            if status == "matched" and span is not None:
                content = messages[span["message_index"]]["content"]
                candidates.append({
                    "record_id": record_id,
                    "source_row": source_row,
                    "instance_id": ids[0],
                    "problem_statement": problem,
                    "response": content[span["start"]:span["end"]],
                    "response_span": span,
                    "messages": messages,
                })
            source_row += 1

    summary = {
        "source_trajectories": str(trajectories),
        "task_index": str(task_index),
        "source_rows": source_row,
        "task_match_status": dict(statuses),
        "response_status": dict(reasons),
        "candidate_rows": len(candidates),
        "candidate_tasks": len({record["instance_id"] for record in candidates}),
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    write_jsonl_new(output_dir / "candidates.jsonl", candidates)
    write_jsonl_new(output_dir / "audit.jsonl", audit)
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary
