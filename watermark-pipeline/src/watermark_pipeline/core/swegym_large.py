"""Resumable watermark generation for the frozen 200-task SWE-Gym carrier set."""

from __future__ import annotations

import os
import time
from collections import Counter
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock
from typing import Any

from .semantic_pipeline import (
    ResponseEmbeddingLimitError,
    _encoder,
    _load_semantic_config,
)
from .semantic_records import load_records, write_jsonl_new
from .swegym_pilot import (
    _append_event,
    _export_dataset,
    _private_keys,
    _publish,
    _read_json,
    _score_and_rewrite,
    _write_json,
)


EXPECTED_RECORDS = 200
EXPECTED_MESSAGE = "0101010101010101"


def _load_environment_file(path: Path) -> None:
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line.removeprefix("export ").strip()
        if "=" not in line:
            continue
        name, value = line.split("=", 1)
        name = name.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if name and name not in os.environ:
            os.environ[name] = value


def _validate_candidate(row: Mapping[str, Any], index: int) -> None:
    record_id = row.get("record_id")
    instance_id = row.get("instance_id")
    response = row.get("response")
    span = row.get("response_span")
    messages = row.get("messages")
    if not isinstance(record_id, str) or not record_id:
        raise ValueError(f"candidate {index} has no record_id")
    if not isinstance(instance_id, str) or not instance_id:
        raise ValueError(f"candidate {record_id} has no instance_id")
    if not isinstance(response, str) or not response.strip():
        raise ValueError(f"candidate {record_id} has an empty terminal response")
    if not isinstance(span, Mapping) or not isinstance(messages, list):
        raise ValueError(f"candidate {record_id} has no usable response span")
    message_index = span.get("message_index")
    start = span.get("start")
    end = span.get("end")
    if (
        isinstance(message_index, bool)
        or not isinstance(message_index, int)
        or isinstance(start, bool)
        or not isinstance(start, int)
        or isinstance(end, bool)
        or not isinstance(end, int)
        or not 0 <= message_index < len(messages)
    ):
        raise ValueError(f"candidate {record_id} has an invalid response span")
    message = messages[message_index]
    content = message.get("content") if isinstance(message, Mapping) else None
    if not isinstance(content, str) or content[start:end] != response:
        raise ValueError(f"candidate {record_id} response does not match its source span")


def _freeze_input(
    candidates_path: Path,
    output: Path,
    *,
    limit: int | None,
    allow_partial: bool,
) -> list[dict[str, Any]]:
    candidates = load_records(candidates_path)
    if len(candidates) != EXPECTED_RECORDS and not allow_partial:
        raise ValueError(
            f"SWE-Gym large run requires {EXPECTED_RECORDS} candidates, found {len(candidates)}"
        )
    selected = candidates if limit is None else candidates[:limit]
    record_ids: set[str] = set()
    instance_ids: set[str] = set()
    for index, row in enumerate(selected, start=1):
        _validate_candidate(row, index)
        record_id = row["record_id"]
        instance_id = row["instance_id"]
        if record_id in record_ids:
            raise ValueError(f"duplicate record_id: {record_id}")
        if instance_id in instance_ids:
            raise ValueError(f"duplicate instance_id: {instance_id}")
        record_ids.add(record_id)
        instance_ids.add(instance_id)

    path = output / "input.jsonl"
    if path.exists():
        frozen = load_records(path)
        if frozen != selected:
            raise ValueError("large-run input changed; choose a new output directory")
    else:
        write_jsonl_new(path, selected)
    return selected


def _generation_manifest(
    section: Mapping[str, Any],
    candidates_path: Path,
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "dataset": "SWE-Gym large 200",
        "source_candidates": str(candidates_path.resolve()),
        "record_ids": [row["record_id"] for row in rows],
        "terminal_response_source": "frozen_source_trajectory_response",
        "response_policy": {
            "seed_from_terminal_response": True,
            "use_process_thought_as_seed": False,
            "harness_side_fallback": False,
        },
        "watermark": {
            key: section[key]
            for key in (
                "watermark_message",
                "code_modulus",
                "target_signs",
                "min_margin",
                "embedding_model",
                "reject_overlong_response_spans",
            )
        },
        "rewrite": {
            key: value
            for key, value in section["rewriter"].items()
            if key != "api_key"
        },
        "runtime": {
            "embedding_device": section.get("device", "cpu"),
            "embedding_max_tokens": 512,
        },
    }


def _result_stub(row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "record_id": row["record_id"],
        "instance_id": row["instance_id"],
        "source_row": row.get("source_row"),
        "task_sro": None,
        "original_response": row["response"],
        "response": row["response"],
        "response_source": "frozen_source_trajectory_response",
        "source_response_span": row["response_span"],
        "rewrite_rounds": 0,
        "rewrite_requests": 0,
        "returned_candidates": 0,
    }


def _process_row(
    row: dict[str, Any],
    output: Path,
    config: Mapping[str, Any],
    encoder: Any,
) -> dict[str, Any]:
    item = output / "items" / row["record_id"]
    path = item / "result.json"
    if path.exists():
        return _read_json(path)
    item.mkdir(parents=True, exist_ok=True)
    result = _result_stub(row)
    try:
        _score_and_rewrite(result, row, item, config, encoder)
    except ResponseEmbeddingLimitError as error:
        result.update(status="response_overlong", reason=str(error))
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        result.update(status="local_error", reason=f"{type(error).__name__}: {error}")
    _write_json(path, result)
    return result


def run_swegym_large(
    candidates_path: Path,
    output: Path,
    configuration: Path,
    *,
    workers: int = 1,
    limit: int | None = None,
    allow_partial: bool = False,
) -> dict[str, Any]:
    """Generate watermarked terminal responses with resumable per-task artifacts."""
    if not 1 <= workers <= 8:
        raise ValueError("workers must be between 1 and 8")
    if limit is not None and not 1 <= limit <= EXPECTED_RECORDS:
        raise ValueError(f"limit must be between 1 and {EXPECTED_RECORDS}")
    repository_root = Path(__file__).resolve().parents[4]
    _load_environment_file(repository_root / ".env")
    output.mkdir(parents=True, exist_ok=True)
    (output / "items").mkdir(exist_ok=True)
    started = time.monotonic()
    rows = _freeze_input(
        candidates_path,
        output,
        limit=limit,
        allow_partial=allow_partial,
    )
    _, section, _ = _load_semantic_config(configuration, mode="watermark")
    message = str(section["watermark_message"])
    if message != EXPECTED_MESSAGE:
        raise ValueError(
            f"large run requires the frozen 16-bit message {EXPECTED_MESSAGE}"
        )
    if str(section.get("target_signs")) != "+-":
        raise ValueError("large run requires target_signs='+-'")
    if int(section["code_modulus"]) != 256:
        raise ValueError("large run requires code_modulus=256")
    if float(section.get("min_margin")) != 0.02:
        raise ValueError("large run requires min_margin=0.02")

    manifest = _generation_manifest(section, candidates_path, rows)
    manifest_path = output / "manifest.json"
    if manifest_path.exists() and _read_json(manifest_path) != manifest:
        raise ValueError("large-run configuration changed; choose a new output directory")
    _write_json(manifest_path, manifest)
    config = {**section, **_private_keys(output), "target_signs": "+-"}
    resumed_item_count = sum(
        (output / "items" / row["record_id"] / "result.json").exists()
        for row in rows
    )

    encoder_lock = Lock()
    encoders: dict[int, Any] = {}

    def process(row: dict[str, Any]) -> dict[str, Any]:
        thread_id = __import__("threading").get_ident()
        with encoder_lock:
            encoder = encoders.get(thread_id)
            if encoder is None:
                encoder = _encoder(config)
                encoder.encode("Here is a summary of the work on this task.")
                encoders[thread_id] = encoder
        return _process_row(row, output, config, encoder)

    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(process, row) for row in rows]
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            _publish(output, rows, results, started)
            print(
                f"{len(results)}/{len(rows)} {result['record_id']} "
                f"{result['status']} rounds={result['rewrite_rounds']}",
                flush=True,
            )

    by_record = {result["record_id"]: result for result in results}
    ordered = [by_record[row["record_id"]] for row in rows]
    summary = _publish(output, rows, ordered, started)
    _export_dataset(output, rows, ordered)
    summary.update(
        {
            "terminal_response_seed_coverage": len(rows),
            "terminal_response_seed_total": len(rows),
            "source_thought_seed_count": 0,
            "outcomes": dict(Counter(result["status"] for result in ordered)),
            "resumed_item_count": resumed_item_count,
        }
    )
    _write_json(output / "summary.json", summary)
    return summary
