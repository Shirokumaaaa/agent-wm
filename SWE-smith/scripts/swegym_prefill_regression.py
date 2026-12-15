#!/usr/bin/env python3
"""Run SWE-Gym watermark regression by prefilling a trajectory and generating its response."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from response_harness import clean_text, load_env_file


ROOT = Path(__file__).resolve().parents[2]
WATERMARK_SRC = ROOT / "watermark-pipeline/src"
if str(WATERMARK_SRC) not in sys.path:
    sys.path.insert(0, str(WATERMARK_SRC))

from watermark_pipeline.core.runtime_config import (  # noqa: E402
    FINAL_RESPONSE_INSTRUCTION,
    build_chat_completion_payload,
    env_float,
    env_int,
    env_text,
    env_relpath,
    resolve_repo_path,
)


FINAL_INSTRUCTION = FINAL_RESPONSE_INSTRUCTION

TOOL_TEXT = re.compile(r"^\s*<(?:function|tool_call)\b", re.IGNORECASE)


def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(
                json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n"
            )
    temporary.replace(path)


def read_candidates(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def validate_candidate(row: dict[str, Any], index: int) -> None:
    record_id = row.get("record_id")
    messages = row.get("messages")
    span = row.get("response_span")
    response = row.get("response")
    if not isinstance(record_id, str) or not record_id:
        raise ValueError(f"candidate {index} has no record_id")
    if not isinstance(messages, list) or not messages:
        raise ValueError(f"candidate {record_id} has no messages")
    if not isinstance(span, dict):
        raise ValueError(f"candidate {record_id} has no response_span")
    message_index = span.get("message_index")
    start = span.get("start")
    end = span.get("end")
    if (
        not isinstance(message_index, int)
        or not 0 < message_index < len(messages)
        or not isinstance(start, int)
        or not isinstance(end, int)
    ):
        raise ValueError(f"candidate {record_id} has an invalid response span")
    if messages[message_index].get("role") != "assistant":
        raise ValueError(f"candidate {record_id} response is not an assistant message")
    content = messages[message_index].get("content")
    if not isinstance(content, str) or content[start:end] != response:
        raise ValueError(f"candidate {record_id} response span does not match")
    for prefix_index, message in enumerate(messages[:message_index]):
        if not isinstance(message, dict):
            raise ValueError(
                f"candidate {record_id} prefix message {prefix_index} is not an object"
            )
        if message.get("role") not in {"system", "user", "assistant"}:
            raise ValueError(
                f"candidate {record_id} has unsupported role in prefix: "
                f"{message.get('role')!r}"
            )
        if not isinstance(message.get("content"), str):
            raise ValueError(
                f"candidate {record_id} prefix message {prefix_index} has no text"
            )


def build_prefill_messages(row: dict[str, Any]) -> list[dict[str, str]]:
    message_index = int(row["response_span"]["message_index"])
    messages = [
        {"role": str(message["role"]), "content": str(message["content"])}
        for message in row["messages"][:message_index]
    ]
    messages.append({"role": "user", "content": FINAL_INSTRUCTION})
    return messages


def request_once(
    *,
    endpoint: str,
    model: str,
    api_key: str,
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int,
    timeout: float,
) -> dict[str, Any]:
    payload = build_chat_completion_payload(
        endpoint=endpoint,
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    request = urllib.request.Request(
        endpoint,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def generate_prefill_response(
    *,
    endpoint: str,
    model: str,
    api_key: str,
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int,
    timeout: float,
    attempts: int,
) -> dict[str, Any]:
    errors = []
    for attempt in range(1, attempts + 1):
        try:
            data = request_once(
                endpoint=endpoint,
                model=model,
                api_key=api_key,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=timeout,
            )
            choice = data["choices"][0]
            message = choice.get("message") or {}
            content = clean_text(message.get("content"))
            tool_calls = message.get("tool_calls") or []
            if tool_calls or TOOL_TEXT.match(content):
                raise ValueError("model returned a tool action instead of a response")
            if not content:
                raise ValueError("model returned an empty response")
            return {
                "status": "ok",
                "response": content,
                "attempts": attempt,
                "error": None,
                "finish_reason": choice.get("finish_reason"),
                "usage": data.get("usage"),
                "response_model": data.get("model"),
            }
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")[:1000]
            errors.append(f"attempt {attempt}: HTTP {error.code}: {detail}")
            if error.code in {400, 401, 402, 403, 404}:
                break
        except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
            errors.append(f"attempt {attempt}: {type(error).__name__}: {error}")
        if attempt < attempts:
            time.sleep(min(2.0 * attempt, 10.0))
    return {
        "status": "failed",
        "response": "",
        "attempts": len(errors),
        "error": "; ".join(errors),
        "finish_reason": None,
        "usage": None,
        "response_model": None,
    }


def process_row(
    row: dict[str, Any],
    output: Path,
    *,
    endpoint: str,
    model: str,
    api_key: str,
    temperature: float,
    max_tokens: int,
    timeout: float,
    attempts: int,
) -> dict[str, Any]:
    path = output / "items" / row["record_id"] / "result.json"
    cached = read_json(path)
    if isinstance(cached, dict):
        return cached
    messages = build_prefill_messages(row)
    started = time.monotonic()
    generated = generate_prefill_response(
        endpoint=endpoint,
        model=model,
        api_key=api_key,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=timeout,
        attempts=attempts,
    )
    result = {
        "record_id": row["record_id"],
        "instance_id": row["instance_id"],
        "problem_statement": row["problem_statement"],
        "response": generated["response"],
        "model": model,
        "response_source": "prefill_model_response",
        "status": generated["status"],
        "response_text": generated["response"],
        "original_response": row["response"],
        "target_message_index": row["response_span"]["message_index"],
        "prefix_message_count": len(messages) - 1,
        "prefix_characters": sum(len(message["content"]) for message in messages[:-1]),
        "instruction_characters": len(FINAL_INSTRUCTION),
        "attempts": generated["attempts"],
        "error": generated["error"],
        "finish_reason": generated["finish_reason"],
        "usage": generated["usage"],
        "response_model": generated["response_model"],
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    write_json(path, result)
    return result


def run(args: argparse.Namespace) -> dict[str, Any]:
    load_env_file(args.env_file)
    candidates = read_candidates(args.candidates)
    if args.limit is not None:
        candidates = candidates[: args.limit]
    if len(candidates) != 200 and not args.allow_partial:
        raise ValueError(
            f"formal regression requires 200 candidates, found {len(candidates)}"
        )
    seen = set()
    for index, row in enumerate(candidates, start=1):
        validate_candidate(row, index)
        if row["record_id"] in seen:
            raise ValueError(f"duplicate record_id: {row['record_id']}")
        seen.add(row["record_id"])
    api_key = os.getenv(args.api_key_env, "")
    if not api_key:
        raise ValueError(f"missing API key environment variable: {args.api_key_env}")

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "strategy": "trajectory_prefix_prefill",
        "dataset": "SWE-Gym large 200",
        "candidate_file": str(args.candidates.resolve()),
        "record_ids": [row["record_id"] for row in candidates],
        "endpoint": args.endpoint,
        "model": args.model,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "timeout_seconds": args.timeout,
        "attempts": args.attempts,
        "instruction": FINAL_INSTRUCTION,
        "prefix_boundary": "messages[:response_span.message_index]",
        "tools_enabled": False,
        "training_data_changed": False,
    }
    manifest_path = output / "manifest.json"
    if manifest_path.exists() and read_json(manifest_path) != manifest:
        raise ValueError("prefill regression configuration changed")
    write_json(manifest_path, manifest)

    results = []
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [
            pool.submit(
                process_row,
                row,
                output,
                endpoint=args.endpoint,
                model=args.model,
                api_key=api_key,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                timeout=args.timeout,
                attempts=args.attempts,
            )
            for row in candidates
        ]
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(
                f"{len(results)}/{len(candidates)} "
                f"{result['record_id']} {result['status']} "
                f"chars={len(result['response_text'])}",
                flush=True,
            )

    by_id = {result["record_id"]: result for result in results}
    ordered = [by_id[row["record_id"]] for row in candidates]
    write_jsonl(output / "responses.jsonl", ordered)
    outcomes = Counter(result["status"] for result in ordered)
    summary = {
        "total": len(ordered),
        "outcomes": dict(outcomes),
        "direct_response_rate": outcomes.get("ok", 0) / len(ordered),
        "missing_count": len(ordered) - outcomes.get("ok", 0),
        "response_characters": {
            "min": min((len(row["response_text"]) for row in ordered), default=0),
            "max": max((len(row["response_text"]) for row in ordered), default=0),
            "mean": (
                sum(len(row["response_text"]) for row in ordered) / len(ordered)
                if ordered
                else 0
            ),
        },
        "elapsed_seconds": round(time.monotonic() - started, 3),
        "training_data_changed": False,
        "docker_used": False,
    }
    write_json(output / "summary.json", summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--endpoint")
    parser.add_argument("--model")
    parser.add_argument("--api-key-env")
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--timeout", type=float)
    parser.add_argument("--attempts", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    load_env_file(args.env_file or ROOT / ".env")
    args.candidates = (
        resolve_repo_path(args.candidates)
        if args.candidates is not None
        else env_relpath("SWEGYM_PREFILL_CANDIDATES")
    )
    args.output_dir = (
        resolve_repo_path(args.output_dir)
        if args.output_dir is not None
        else env_relpath("SWEGYM_PREFILL_OUTPUT_DIR")
    )
    args.endpoint = args.endpoint or env_text("SWEGYM_PREFILL_ENDPOINT")
    args.model = args.model or env_text("SWEGYM_PREFILL_MODEL")
    args.api_key_env = args.api_key_env or env_text("SWEGYM_PREFILL_API_KEY_ENV")
    args.workers = args.workers if args.workers is not None else env_int("SWEGYM_PREFILL_WORKERS")
    args.temperature = (
        args.temperature
        if args.temperature is not None
        else env_float("SWEGYM_PREFILL_TEMPERATURE")
    )
    args.max_tokens = (
        args.max_tokens
        if args.max_tokens is not None
        else env_int("SWEGYM_PREFILL_MAX_TOKENS")
    )
    args.timeout = (
        args.timeout
        if args.timeout is not None
        else env_float("SWEGYM_PREFILL_TIMEOUT_SECONDS")
    )
    args.attempts = (
        args.attempts
        if args.attempts is not None
        else env_int("SWEGYM_PREFILL_ATTEMPTS")
    )
    if not 1 <= args.workers <= 16:
        parser.error("--workers must be between 1 and 16")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    summary = run(args)
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
