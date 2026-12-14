from __future__ import annotations

import hashlib
import json
import os
import secrets
import statistics
import threading
import time
from collections import Counter
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any

from .response_rewriter import OpenAICompatibleRewriter
from .semantic_pipeline import (
    ResponseEmbeddingLimitError,
    _encoder,
    _evaluate,
    _generation_acceptable,
    _load_semantic_config,
    _response_spans,
    _rewrite_response,
)
from .semantic_records import load_records, write_jsonl_new


SRO_PROMPT = (
    "From the given software engineering problem, extract exactly one subject-relation-object "
    "triple that represents its central reported behavior or requested change. Use names and "
    "facts from the problem. The subject is the affected entity, the relation describes the "
    "behavior or required change, and the object is what the behavior concerns. Preserve "
    "negation and qualifiers. Use NA for a field the problem does not support. Return only "
    'a JSON object with three nonempty string fields: "subject", "relation", "object".'
)
SRO_FIELDS = {"subject", "relation", "object"}
KEY_NAMES = ("key_secret", "key_query", "key_response")
SAMPLE_SEED = "swegym-pilot-30-v1"
PRICE_URL = "https://api-docs.deepseek.com/quick_start/pricing"
PEAK_RATES = (0.006, 0.30, 1.20)
OFF_PEAK_RATES = (0.003, 0.15, 0.60)


def _write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _freeze_records(candidates_path: Path, output: Path) -> list[dict[str, Any]]:
    path = output / "input.jsonl"
    if path.exists():
        records = load_records(path)
        if len(records) != 30 or len({row["instance_id"] for row in records}) != 30:
            raise ValueError("Frozen run inputs must contain 30 distinct tasks")
        return records
    by_task: dict[str, dict[str, Any]] = {}
    for row in sorted(load_records(candidates_path), key=lambda row: row["source_row"]):
        by_task.setdefault(row["instance_id"], row)
    ranked = sorted(
        by_task,
        key=lambda task: hashlib.sha256(f"{SAMPLE_SEED}:{task}".encode()).digest(),
    )
    if len(ranked) < 30:
        raise ValueError("SWE-Gym pilot requires at least 30 distinct candidate tasks")
    records = [by_task[task] for task in ranked[:30]]
    write_jsonl_new(path, records)
    return records


def _private_keys(output: Path) -> dict[str, str]:
    path = output / "watermark-keys.json"
    if path.exists():
        return _read_json(path)
    keys = {name: secrets.token_hex(32) for name in KEY_NAMES}
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        json.dump(keys, stream)
    return keys


def _append_event(path: Path, phase: str, event: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"phase": phase, **event}, ensure_ascii=False) + "\n")


def _extract_sro(row: dict[str, Any], item: Path, config: Mapping[str, Any]) -> dict[str, Any]:
    path = item / "sro.json"
    if path.exists():
        return _read_json(path)
    client = OpenAICompatibleRewriter(
        {**config, "temperature": 0, "max_tokens": 256},
        lambda event: _append_event(item / "requests.jsonl", "sro", event),
    )
    raw = None
    failures = []
    for _ in range(2):
        try:
            reply = client.complete([
                {"role": "system", "content": SRO_PROMPT},
                {"role": "user", "content": row["problem_statement"]},
            ])
            message = reply["choices"][0]["message"]["content"]
            if not isinstance(message, str):
                raise ValueError("SRO response content is not text")
            raw = message
            text = message.strip()
            if text.startswith("```"):
                text = text.removeprefix("```").removeprefix("json").removesuffix("```").strip()
            parsed = json.loads(text)
            if not isinstance(parsed, dict) or set(parsed) != SRO_FIELDS or any(
                not isinstance(v, str) or not v.strip() for v in parsed.values()
            ):
                raise ValueError("SRO response must have three nonempty string fields")
            result = {"task_sro": {k: v.strip() for k, v in parsed.items()}, "raw": raw}
            _write_json(path, result)
            return result
        except (IndexError, KeyError, RuntimeError, TypeError, ValueError) as error:
            failures.append(str(error))
    result = {"task_sro": None, "raw": raw, "errors": failures}
    _write_json(path, result)
    return result


def _scores(evaluation: Any) -> dict[str, Any]:
    return {
        "selected_index": evaluation.selected_index,
        "encoded_code": evaluation.encoded_code,
        "signs": evaluation.signs,
        "projections": evaluation.projections,
        "target_margins": evaluation.target_margins,
        "write_hit": _generation_acceptable(evaluation),
    }


def _watermark_record(
    row: dict[str, Any], item: Path, sro: dict[str, Any], config: Mapping[str, Any], encoder: Any,
) -> dict[str, Any]:
    path = item / "result.json"
    if path.exists():
        return _read_json(path)
    result = {
        "record_id": row["record_id"],
        "instance_id": row["instance_id"],
        "source_row": row["source_row"],
        "task_sro": sro["task_sro"],
        "original_response": row["response"],
        "response": row["response"],
        "rewrite_rounds": 0,
        "rewrite_requests": 0,
        "returned_candidates": 0,
    }
    if sro["task_sro"] is None:
        result.update(status="sro_failed", reason="SRO extraction did not return a valid triple")
    else:
        try:
            _score_and_rewrite(result, row, item, config, encoder)
        except ResponseEmbeddingLimitError as error:
            result.update(status="response_overlong", reason=str(error))
    _write_json(path, result)
    return result


def _score_and_rewrite(
    result: dict[str, Any], row: Mapping[str, Any], item: Path, config: Mapping[str, Any], encoder: Any,
) -> None:
    query = row["problem_statement"]
    response = row["response"]
    message = config["watermark_message"]
    spans = _response_spans(response, config, encoder)
    query_embedding = encoder.encode(query)
    initial = _evaluate(config, message, query_embedding, encoder.encode_many([span.text for span in spans]))
    result.update(query_tokens=encoder.token_counts([query])[0], before=_scores(initial))
    if _generation_acceptable(initial):
        result.update(status="original_hit", after=_scores(initial))
        return
    rewrite = config["rewriter"]
    client = OpenAICompatibleRewriter(
        rewrite,
        lambda event: _append_event(item / "requests.jsonl", "rewrite", event),
    )
    response, _, _, final, rounds, calls, trace, reason = _rewrite_response(
        section=config, message=message, encoder=encoder, query=query,
        query_embedding=query_embedding, response=response, spans=spans, rewriter=client,
        max_rounds=rewrite["max_rounds"], top_k_sentences=rewrite["top_k_sentences"],
        candidate_count=rewrite["candidates_per_sentence"],
    )
    if _generation_acceptable(final):
        status = "rewritten_hit"
    elif any("error" in round_data for round_data in trace):
        status = "rewrite_request_failed"
    else:
        status = "not_hit"
    result.update(
        status=status, reason=reason, response=response, after=_scores(final),
        rewrite_rounds=rounds, rewrite_requests=calls, rewrite_trace=trace,
        returned_candidates=sum(round_data["returned_candidates"] for round_data in trace),
    )


def _usage_summary(events: list[dict[str, Any]]) -> dict[str, Any]:
    totals: Counter[str] = Counter(
        requests=0, requests_with_usage=0, input_tokens=0, cache_hit_tokens=0,
        cache_miss_tokens=0, output_tokens=0,
    )
    cost = 0.0
    for event in events:
        totals["requests"] += 1
        usage = event.get("usage")
        if not isinstance(usage, Mapping) or not isinstance(usage.get("prompt_tokens"), int):
            continue
        inputs = usage["prompt_tokens"]
        details = usage.get("prompt_tokens_details") or {}
        hit = usage.get("prompt_cache_hit_tokens", details.get("cached_tokens", 0))
        miss = usage.get("prompt_cache_miss_tokens", inputs - hit)
        outputs = usage.get("completion_tokens", 0)
        totals.update(requests_with_usage=1, input_tokens=inputs, cache_hit_tokens=hit, cache_miss_tokens=miss, output_tokens=outputs)
        utc = datetime.fromisoformat(event["started_at"])
        rates = PEAK_RATES if utc.weekday() < 5 and (1 <= utc.hour < 4 or 6 <= utc.hour < 10) else OFF_PEAK_RATES
        cost += (hit * rates[0] + miss * rates[1] + outputs * rates[2]) / 1_000_000
    return {**totals, "estimated_cost_usd": round(cost, 6)}


def _request_events(output: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for path in (output / "items").glob("*/requests.jsonl")
        for line in path.read_text(encoding="utf-8").splitlines(keepends=True)
        if line.endswith("\n") and line.strip()
    ]


def _publish(output: Path, rows: list[dict[str, Any]], results: list[dict[str, Any]], started: float) -> dict[str, Any]:
    events = _request_events(output)
    sro = _usage_summary([event for event in events if event["phase"] == "sro"])
    rewrite = _usage_summary([event for event in events if event["phase"] == "rewrite"])
    counts = Counter(result["status"] for result in results)
    attempted = [result for result in results if result["rewrite_rounds"]]
    scored = [result for result in results if "before" in result and "after" in result]
    rounds = [result["rewrite_rounds"] for result in results]
    cost = sro["estimated_cost_usd"] + rewrite["estimated_cost_usd"]
    manifest = _read_json(output / "manifest.json")
    watermark = manifest["watermark"]
    signs, margin = watermark["target_signs"], watermark["min_margin"]
    projection_summary = {
        label: {
            "sign_hits": sum(result[label]["signs"] == signs for result in scored),
            "mean_total_shortfall": statistics.mean(
                sum(max(0.0, margin - value) for value in result[label]["target_margins"])
                for result in scored
            ) if scored else None,
        }
        for label in ("before", "after")
    }
    summary = {
        "selected": len(rows), "completed": len(results), "outcomes": dict(counts),
        "rewrite_attempted": len(attempted),
        "new_hit_rate_among_attempted": counts["rewritten_hit"] / len(attempted) if attempted else None,
        "final_hits": counts["original_hit"] + counts["rewritten_hit"],
        "rounds_total": sum(rounds),
        "mean_rewrite_requests_completed": statistics.mean(row["rewrite_requests"] for row in results) if results else None,
        "mean_rounds_completed": statistics.mean(rounds) if rounds else None,
        "mean_rounds_attempted": statistics.mean(row["rewrite_rounds"] for row in attempted) if attempted else None,
        "median_rounds_attempted": statistics.median(row["rewrite_rounds"] for row in attempted) if attempted else None,
        "max_rounds_attempted": max(rounds, default=0),
        "reached_round_limit": sum(result["rewrite_rounds"] == manifest["rewrite"]["max_rounds"] for result in attempted),
        "returned_candidates": sum(row["returned_candidates"] for row in results),
        "overlong_candidates": sum(
            turn["overlong_candidates"] for row in results for turn in row.get("rewrite_trace", ())
        ),
        "query_over_512": sum(row.get("query_tokens", 0) > 512 for row in results),
        "projection_summary": projection_summary,
        "sro": sro, "rewrite": rewrite, "estimated_total_cost_usd": round(cost, 6),
        "estimated_rewrite_cost_per_new_hit_usd": (
            round(rewrite["estimated_cost_usd"] / counts["rewritten_hit"], 6) if counts["rewritten_hit"] else None
        ),
        "pricing_source": PRICE_URL,
        "cost_estimate_basis": "UTC weekday/hour rates, excluding any public-holiday adjustment and requests without usage",
        "elapsed_seconds_this_invocation": round(time.monotonic() - started, 2),
        "elapsed_seconds_from_input_freeze": round(time.time() - (output / "input.jsonl").stat().st_mtime, 2),
    }
    _write_json(output / "summary.json", summary)
    return summary


def _export_dataset(output: Path, rows: list[dict[str, Any]], results: list[dict[str, Any]]) -> None:
    by_record = {result["record_id"]: result for result in results}
    _write_jsonl(output / "results.jsonl", [by_record[row["record_id"]] for row in rows])
    annotated = []
    for row in rows:
        result = by_record[row["record_id"]]
        annotated.append({
            **row,
            "task_sro": result["task_sro"],
            "watermark_status": result["status"],
            "candidate_response": result["response"],
        })
    _write_jsonl(output / "annotated.jsonl", annotated)
    for name, replace_response in (("clean", False), ("watermarked", True)):
        dataset = []
        for row in rows:
            result = by_record[row["record_id"]]
            if result["status"] not in {"original_hit", "rewritten_hit"}:
                continue
            messages = [message.copy() for message in row["messages"]]
            span = row["response_span"]
            message = messages[span["message_index"]]
            if message["content"][span["start"]:span["end"]] != row["response"]:
                raise ValueError(f"Frozen response span changed for {row['record_id']}")
            if replace_response:
                original = message["content"]
                message["content"] = original[:span["start"]] + result["response"] + original[span["end"]:]
            dataset.append({
                **row, "messages": messages, "task_sro": result["task_sro"],
                "response": result["response"] if replace_response else row["response"],
                "source_response_span": span,
                "response_span": {**span, "end": span["start"] + len(result["response"])} if replace_response else span,
                "watermark_status": result["status"],
            })
        _write_jsonl(output / f"{name}.jsonl", dataset)


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    temporary = path.with_suffix(".jsonl.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def run_swegym_pilot(candidates_path: Path, output: Path, config_path: Path, workers: int) -> dict[str, Any]:
    if not 1 <= workers <= 8:
        raise ValueError("workers must be between 1 and 8")
    started = time.monotonic()
    output.mkdir(parents=True, exist_ok=True)
    rows = _freeze_records(candidates_path, output)
    _, config, _ = _load_semantic_config(config_path, mode="watermark")
    manifest = {
        "sample_seed": SAMPLE_SEED, "source_candidates": str(candidates_path.resolve()),
        "query_key_source": "problem_statement embedding",
        "watermark": {k: config[k] for k in ("watermark_message", "code_modulus", "target_signs", "min_margin", "embedding_model", "reject_overlong_response_spans")},
        "rewrite": {k: v for k, v in config["rewriter"].items() if k != "api_key"},
        "sro": {"system_prompt": SRO_PROMPT, "temperature": 0, "max_tokens": 256, "max_requests": 2},
        "task_ids": [row["instance_id"] for row in rows],
        "runtime": {"embedding_device": config["device"], "embedding_max_tokens": 512, "workers": workers},
    }
    manifest_path = output / "manifest.json"
    if manifest_path.exists() and _read_json(manifest_path) != manifest:
        raise ValueError("Pilot configuration changed; use a new output directory")
    _write_json(manifest_path, manifest)
    config = {**config, **_private_keys(output)}
    for row in rows:
        (output / "items" / row["record_id"]).mkdir(parents=True, exist_ok=True)
    encoders = threading.local()
    encoder_init_lock = threading.Lock()

    def rewrite_row(row: dict[str, Any], sro: dict[str, Any]) -> dict[str, Any]:
        item = output / "items" / row["record_id"]
        cached_path = item / "result.json"
        if cached_path.exists():
            return _read_json(cached_path)
        try:
            if not hasattr(encoders, "encoder"):
                with encoder_init_lock:
                    encoder = _encoder(config)
                    if sro["task_sro"] is not None:
                        encoder.token_counts([row["response"]])
                    encoders.encoder = encoder
            return _watermark_record(row, item, sro, config, encoders.encoder)
        except (OSError, RuntimeError, ValueError) as error:
            result = {
                "record_id": row["record_id"], "instance_id": row["instance_id"],
                "source_row": row["source_row"], "task_sro": sro["task_sro"],
                "original_response": row["response"], "response": row["response"],
                "status": "local_error", "reason": str(error), "rewrite_rounds": 0,
                "rewrite_requests": 0, "returned_candidates": 0,
            }
            _write_json(item / "result.json", result)
            return result

    results = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        sros = list(pool.map(lambda row: _extract_sro(row, output / "items" / row["record_id"], config["rewriter"]), rows))
        print(f"SRO: {sum(sro['task_sro'] is not None for sro in sros)}/{len(rows)}", flush=True)
        futures = [pool.submit(rewrite_row, row, sro) for row, sro in zip(rows, sros, strict=True)]
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            summary = _publish(output, rows, results, started)
            print(f"{len(results)}/{len(rows)} {result['record_id']} {result['status']} rounds={result['rewrite_rounds']}", flush=True)
    _export_dataset(output, rows, results)
    return summary
