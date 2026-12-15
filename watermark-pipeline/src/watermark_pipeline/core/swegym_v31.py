"""Fact-reordering semantic watermark v3.1 for SWE-Gym responses."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from .detection.semantic_hyperplane import (
    derive_plane_normals,
    encode_watermark_bits,
    select_bit_index,
)
from .embeddings.bge import BGEEncoder
from .response_rewriter import OpenAICompatibleRewriter
from .runtime_config import (
    FINAL_RESPONSE_INSTRUCTION,
    env_bool,
    env_float,
    env_int,
    env_relpath,
    env_text,
    load_repo_env,
)
from .semantic_records import load_records
from .sentence_segmentation import split_response_sentences


CAT_RANK = {
    category: index
    for index, category in enumerate(
        [
            "root_cause",
            "implementation",
            "behavioral_impact",
            "verification",
            "final_status",
            "other",
        ]
    )
}

FACT_PROMPT = """Analyze this software-engineering agent trajectory and extract atomic facts
directly supported by execution evidence. Split them into mandatory_facts (must be preserved to keep
the reported outcome correct) and optional_facts (true, supported, but not essential).

For each fact: id, fact (one short sentence), category in {root_cause, implementation,
behavioral_impact, verification, final_status, other}, source (final_response/patch/observation_N),
evidence (short quote, may be empty), dependencies (list of ids).
Do not invent. Do not treat unverified reasoning as fact.

Return ONLY JSON:
{"mandatory_facts":[{"id":"F1","fact":"...","category":"implementation","source":"patch","evidence":"","dependencies":[]}],
 "optional_facts":[{"id":"F2","fact":"...","category":"root_cause","source":"observation_5","evidence":"","dependencies":[]}]}

TRAJECTORY:
{traj}
"""

CANDIDATE_PROMPT = """For each fact, write exactly {count} alternative single-sentence expressions
of the SAME fact. Self-contained, no pronouns pointing to other sentences, no new information,
under {max_words} words each. Vary wording and emphasis.

Return ONLY JSON:
{"F1":["...","...","...","..."]}

FACTS:
{facts}
"""


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _manifest_signature(manifest: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in manifest.items()
        if key != "created_at"
    }


_TERMINAL_RESULT_STATUSES = frozenset(
    {"original_hit", "constructed_hit", "no_salt"}
)


def _result_is_reusable(
    result: Mapping[str, Any],
    *,
    expected_negative_pool_record_ids: list[str],
    fp_max: float,
) -> bool:
    status = result.get("status")
    if status not in _TERMINAL_RESULT_STATUSES:
        return False
    if result.get("negative_pool_record_ids") != expected_negative_pool_record_ids:
        return False
    if status in {"original_hit", "constructed_hit"}:
        fp_sel = result.get("fp_sel")
        if (
            isinstance(fp_sel, bool)
            or not isinstance(fp_sel, (int, float))
            or float(fp_sel) > fp_max
        ):
            return False
    return True


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _message_text(payload: Mapping[str, Any]) -> str:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise RuntimeError("model response has no choices")
    message = choices[0].get("message") if isinstance(choices[0], Mapping) else None
    content = message.get("content") if isinstance(message, Mapping) else None
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            item["text"]
            for item in content
            if isinstance(item, Mapping) and isinstance(item.get("text"), str)
        )
    raise RuntimeError("model response has no text content")


def _parse_json_object(text: str) -> dict[str, Any]:
    value = text.strip()
    if value.startswith("```"):
        value = value.strip("`").removeprefix("json").strip()
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        start = value.find("{")
        end = value.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("model response did not contain a JSON object")
        parsed = json.loads(value[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("model response JSON must be an object")
    return parsed


def _client(prefix: str) -> OpenAICompatibleRewriter:
    return OpenAICompatibleRewriter(
        {
            "base_url": env_text(f"{prefix}_BASE_URL"),
            "model": env_text(f"{prefix}_MODEL"),
            "api_key_env": env_text(f"{prefix}_API_KEY_ENV"),
            "temperature": env_float(f"{prefix}_TEMPERATURE"),
            "max_tokens": env_int(f"{prefix}_MAX_TOKENS"),
            "timeout_seconds": env_float(f"{prefix}_TIMEOUT_SECONDS"),
        }
    )


def _complete(
    client: OpenAICompatibleRewriter,
    messages: list[dict[str, str]],
) -> tuple[str, Mapping[str, Any]]:
    attempts = env_int("WATERMARK_MODEL_ATTEMPTS")
    errors: list[str] = []
    for attempt in range(1, attempts + 1):
        try:
            payload = client.complete(messages)
            content = _message_text(payload).strip()
            if not content:
                raise ValueError("empty model content")
            return content, payload
        except (RuntimeError, ValueError) as error:
            errors.append(f"attempt {attempt}: {type(error).__name__}: {error}")
            if attempt < attempts:
                time.sleep(min(2.0 * attempt, 8.0))
    raise RuntimeError("; ".join(errors))


def _summarize(row: Mapping[str, Any]) -> str:
    span = row.get("response_span")
    if not isinstance(span, Mapping) or not isinstance(span.get("message_index"), int):
        raise ValueError(f"candidate {row.get('record_id')} has no response span")
    message_index = int(span["message_index"])
    messages = row.get("messages")
    if not isinstance(messages, list):
        raise ValueError(f"candidate {row.get('record_id')} has no messages")
    summary_max = env_int("WATERMARK_SUMMARY_MAX_CHARS")
    problem_cap = env_int("WATERMARK_SUMMARY_PROBLEM_CHARS")
    recent_cap = env_int("WATERMARK_SUMMARY_RECENT_CHARS")
    message_cap = env_int("WATERMARK_SUMMARY_MESSAGE_CHARS")
    patch_cap = env_int("WATERMARK_SUMMARY_PATCH_CHARS")
    response_cap = env_int("WATERMARK_SUMMARY_RESPONSE_CHARS")
    caps = {
        "problem": problem_cap,
        "recent": recent_cap,
        "message": message_cap,
        "patch": patch_cap,
        "response": response_cap,
    }
    invalid = [name for name, value in caps.items() if value < 1]
    if invalid:
        raise ValueError(
            "watermark summary caps must be positive integers: "
            + ", ".join(invalid)
        )
    fixed_caps = problem_cap + recent_cap + patch_cap + response_cap
    if fixed_caps + 6 > summary_max:
        raise ValueError(
            "WATERMARK_SUMMARY_* section caps exceed WATERMARK_SUMMARY_MAX_CHARS"
        )
    recent_limit = env_int("WATERMARK_RECENT_MESSAGES")
    task = " ".join(str(row.get("problem_statement", "")).split())
    recent = []
    recent_used = 0
    for message in reversed(messages[:message_index][-recent_limit:]):
        role = str(message.get("role", "unknown"))
        content = " ".join(str(message.get("content", "")).split())
        line = f"- {role}: {content[:message_cap]}"
        remaining = recent_cap - recent_used
        if remaining <= 0:
            break
        if len(line) > remaining:
            line = line[:remaining]
        recent.append(line)
        recent_used += len(line) + 1
    recent.reverse()

    patch = ""
    for key in ("patch", "git_diff", "diff"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            patch = value.strip()
            break
    if not patch:
        for message in reversed(messages[:message_index]):
            content = str(message.get("content", ""))
            if (
                "diff --git " in content
                or content.lstrip().startswith("diff -- ")
                or ("\n--- a/" in content and "\n+++ b/" in content)
            ):
                patch = content.strip()
                break
    if not patch:
        edit_commands = []
        for message in messages[:message_index]:
            content = str(message.get("content", "")).strip()
            if re.search(
                r"<parameter=command>\s*(?:create|str_replace|insert|undo_edit)\s*</parameter>",
                content,
            ):
                edit_commands.append(content)
        patch = "\n\n".join(edit_commands)

    final_response = str(row.get("response", ""))
    if not final_response and 0 <= message_index < len(messages):
        final_response = str(messages[message_index].get("content", ""))
    return "\n\n".join(
        [
            f"TASK:\n{task[:problem_cap]}",
            "RECENT MESSAGES:\n" + "\n".join(recent),
            "SUBMITTED PATCH OR RECORDED EDIT ACTIONS:\n" + patch[:patch_cap],
            "ORIGINAL FINAL RESPONSE:\n" + final_response[:response_cap],
        ]
    )


def _normalize_fact(raw: Any, fallback_id: str, category: str) -> dict[str, Any]:
    if isinstance(raw, str):
        raw = {"fact": raw}
    if not isinstance(raw, Mapping):
        raise ValueError("fact must be an object or string")
    text = str(raw.get("fact", "")).strip()
    if not text:
        raise ValueError("fact text is empty")
    return {
        "id": str(raw.get("id") or fallback_id),
        "fact": text,
        "category": str(raw.get("category") or category),
        "source": str(raw.get("source") or ""),
        "evidence": str(raw.get("evidence") or ""),
        "dependencies": list(raw.get("dependencies") or []),
    }


def _extract_facts(client: OpenAICompatibleRewriter, row: Mapping[str, Any]) -> dict[str, Any]:
    content, payload = _complete(
        client,
        [
            {
                "role": "user",
                "content": FACT_PROMPT.replace("{traj}", _summarize(row)),
            }
        ],
    )
    parsed = _parse_json_object(content)
    mandatory_raw = parsed.get("mandatory_facts") or []
    optional_raw = parsed.get("optional_facts") or []
    if not isinstance(mandatory_raw, list) or not isinstance(optional_raw, list):
        raise ValueError("fact response must contain fact lists")
    optional_limit = env_int("WATERMARK_MAX_OPTIONAL_FACTS")
    mandatory = [
        _normalize_fact(item, f"M{index}", "implementation")
        for index, item in enumerate(mandatory_raw, start=1)
    ]
    optional = [
        _normalize_fact(item, f"O{index}", "other")
        for index, item in enumerate(optional_raw[:optional_limit], start=1)
    ]
    facts = mandatory + optional
    ids = [fact["id"] for fact in facts]
    if len(ids) != len(set(ids)):
        raise ValueError("fact ids are not unique")
    if not facts:
        raise ValueError("no facts extracted")
    return {
        "facts": facts,
        "mandatory": [fact["id"] for fact in mandatory],
        "usage": payload.get("usage"),
        "response_model": payload.get("model"),
        "timestamp": _now(),
    }


def _generate_candidates(
    client: OpenAICompatibleRewriter,
    facts_payload: Mapping[str, Any],
) -> dict[str, Any]:
    facts = facts_payload["facts"]
    count = env_int("WATERMARK_CANDIDATES_PER_FACT")
    max_words = env_int("WATERMARK_CANDIDATE_MAX_WORDS")
    lines = [
        f"- {fact['id']}: {fact['fact']} (category={fact['category']})"
        for fact in facts
    ]
    prompt = (
        CANDIDATE_PROMPT.replace("{count}", str(count))
        .replace("{max_words}", str(max_words))
        .replace("{facts}", "\n".join(lines))
    )
    content, payload = _complete(client, [{"role": "user", "content": prompt}])
    parsed = _parse_json_object(content)
    min_chars = env_int("WATERMARK_MIN_CANDIDATE_CHARS")
    candidates: dict[str, list[str]] = {}
    for fact in facts:
        fact_id = fact["id"]
        raw_values = parsed.get(fact_id) or []
        if not isinstance(raw_values, list):
            continue
        cleaned: list[str] = []
        seen: set[str] = set()
        for item in raw_values:
            text = (
                item.get("text")
                if isinstance(item, Mapping)
                else str(item)
            )
            text = str(text or "").strip()
            if (
                not text
                or len(text) < min_chars
                or len(text.split()) > max_words
                or text in seen
            ):
                continue
            seen.add(text)
            cleaned.append(text)
            if len(cleaned) == count:
                break
        if cleaned:
            candidates[fact_id] = cleaned
    if sum(len(values) for values in candidates.values()) < 2:
        raise ValueError("fewer than two valid candidate sentences")
    return {
        "candidates": candidates,
        "usage": payload.get("usage"),
        "response_model": payload.get("model"),
        "timestamp": _now(),
    }


def _generate_negative(
    client: OpenAICompatibleRewriter,
    row: Mapping[str, Any],
) -> dict[str, Any]:
    span = row.get("response_span")
    message_index = int(span["message_index"])
    messages = [
        {"role": str(message["role"]), "content": str(message["content"])}
        for message in row["messages"][:message_index]
    ]
    messages.append({"role": "user", "content": FINAL_RESPONSE_INSTRUCTION})
    content, payload = _complete(client, messages)
    cleaned = re.sub(r"<tool_call>.*?</tool_call>", "", content, flags=re.DOTALL).strip()
    if not cleaned or re.search(r"<function=|<tool_call>", cleaned, re.IGNORECASE):
        raise ValueError("negative model returned empty content or a tool action")
    return {
        "response": cleaned,
        "usage": payload.get("usage"),
        "response_model": payload.get("model"),
        "timestamp": _now(),
    }


def select_carriers(
    rows: list[dict[str, Any]],
    *,
    count: int,
    seed: str,
) -> list[dict[str, Any]]:
    """Freeze a deterministic one-trajectory-per-task carrier set."""
    by_task: dict[str, dict[str, Any]] = {}
    for row in rows:
        task_id = str(row["instance_id"])
        existing = by_task.get(task_id)
        if existing is None or int(row["source_row"]) < int(existing["source_row"]):
            by_task[task_id] = row
    ranked_ids = sorted(
        by_task,
        key=lambda task_id: hashlib.sha256(
            f"{seed}:{task_id}".encode("utf-8")
        ).digest(),
    )
    if len(ranked_ids) < count:
        raise ValueError(
            f"carrier selection requires {count} unique tasks, found {len(ranked_ids)}"
        )
    selected = [by_task[task_id] for task_id in ranked_ids[:count]]
    for rank, row in enumerate(selected, start=1):
        row["selection_rank"] = rank
        row["selection_seed"] = seed
    return selected


def _encode_sentences(encoder: BGEEncoder, text: str) -> np.ndarray:
    spans = split_response_sentences(text or "")
    sentences = [span.text.strip() for span in spans if span.text.strip()]
    if not sentences and (text or "").strip():
        sentences = [(text or "").strip()]
    if not sentences:
        raise ValueError("response has no sentences")
    return np.asarray(encoder.encode_many(sentences), dtype=np.float64)


def _signed_margin(
    embeddings: np.ndarray,
    normals: np.ndarray,
    target_signs: str,
) -> tuple[float, str]:
    projections = np.mean(embeddings @ normals.T, axis=0)
    signed = [
        float(value) * (1.0 if sign == "+" else -1.0)
        for value, sign in zip(projections, target_signs, strict=True)
    ]
    signs = "".join(
        "+" if value > 0 else "-" if value < 0 else "0"
        for value in projections
    )
    return min(signed), signs


def _solve_selection(
    projections: np.ndarray,
    word_counts: np.ndarray,
    owner: list[str],
    fact_ids: list[str],
    mandatory_ids: set[str],
    *,
    require_mandatory: bool,
    min_sentences: int,
    max_sentences: int,
    min_words: int,
    max_words: int,
    time_limit: float,
) -> tuple[float | None, list[int], int | None]:
    count_candidates = len(owner)
    best: tuple[float | None, list[int], int | None] = (None, [], None)
    for sentence_count in range(min_sentences, max_sentences + 1):
        if sentence_count > count_candidates or sentence_count > len(fact_ids):
            continue
        rows: list[list[float]] = []
        lower: list[float] = []
        upper: list[float] = []
        for plane in range(projections.shape[0]):
            rows.append(
                [float(value) for value in projections[plane, :]]
                + [-float(sentence_count)]
            )
            lower.append(0.0)
            upper.append(np.inf)
        rows.append([1.0] * count_candidates + [0.0])
        lower.append(float(sentence_count))
        upper.append(float(sentence_count))
        for fact_id in fact_ids:
            indices = [index for index, value in enumerate(owner) if value == fact_id]
            if not indices:
                continue
            row = [0.0] * (count_candidates + 1)
            for index in indices:
                row[index] = 1.0
            rows.append(row)
            required = require_mandatory and fact_id in mandatory_ids
            lower.append(1.0 if required else 0.0)
            upper.append(1.0)
        rows.append([float(value) for value in word_counts] + [0.0])
        lower.append(float(min_words))
        upper.append(float(max_words))
        result = milp(
            c=[0.0] * count_candidates + [-1.0],
            constraints=LinearConstraint(
                np.asarray(rows, dtype=float),
                np.asarray(lower, dtype=float),
                np.asarray(upper, dtype=float),
            ),
            integrality=[1] * count_candidates + [0],
            bounds=Bounds(
                [0.0] * count_candidates + [-10.0],
                [1.0] * count_candidates + [10.0],
            ),
            options={"time_limit": float(time_limit), "presolve": True},
        )
        if result.x is None:
            continue
        solved_margin = float(result.x[-1])
        selected = [
            index
            for index in range(count_candidates)
            if result.x[index] > 0.5
        ]
        if best[0] is None or solved_margin > best[0]:
            best = (solved_margin, selected, sentence_count)
    return best


def _fp_rate(
    negative_vectors: Mapping[str, np.ndarray],
    current_id: str,
    normals: np.ndarray,
    target_signs: str,
    fp_lo: float,
) -> tuple[float, int]:
    hits = 0
    total = 0
    for record_id, vector in negative_vectors.items():
        if record_id == current_id:
            continue
        margin, _ = _signed_margin(
            np.asarray(vector, dtype=np.float64)[None, :],
            normals,
            target_signs,
        )
        hits += int(margin >= fp_lo)
        total += 1
    return (hits / total if total else 1.0), total


def run_swegym_v31(
    candidates_path: Path | None = None,
    output_dir: Path | None = None,
    *,
    carrier_count: int | None = None,
    limit: int | None = None,
    workers: int | None = None,
) -> dict[str, Any]:
    load_repo_env()
    candidates_path = candidates_path or env_relpath("SWEGYM_V31_CANDIDATES")
    output_dir = output_dir or env_relpath("SWEGYM_V31_OUTPUT_DIR")
    carrier_count = carrier_count or env_int("SWEGYM_CARRIER_COUNT")
    workers = workers if workers is not None else env_int("SWEGYM_V31_WORKERS")
    if not 1 <= workers <= 8:
        raise ValueError("workers must be between 1 and 8")
    rows = load_records(candidates_path)
    carriers = select_carriers(
        rows,
        count=carrier_count,
        seed=env_text("SWEGYM_CARRIER_SELECTION_SEED"),
    )
    run_rows = carriers if limit is None else carriers[:limit]
    if limit is not None and not 1 <= limit <= carrier_count:
        raise ValueError("limit must be between 1 and carrier_count")

    output_dir.mkdir(parents=True, exist_ok=True)
    items_dir = output_dir / "items"
    items_dir.mkdir(parents=True, exist_ok=True)
    target_signs = env_text("WATERMARK_TARGET_SIGNS")
    target_margin = env_float("WATERMARK_TARGET_MARGIN")
    fp_lo = env_float("WATERMARK_FP_LO")
    fp_max = env_float("WATERMARK_FP_MAX")
    max_salts = env_int("WATERMARK_MAX_SALTS")
    method_version = env_text("WATERMARK_METHOD_VERSION")
    config = {
        "method_version": method_version,
        "message_length": env_int("WATERMARK_BIT_LENGTH"),
        "code_modulus": env_int("WATERMARK_CODE_MODULUS"),
        "target_signs": target_signs,
        "target_margin": target_margin,
        "detection_margin": env_float("WATERMARK_DETECTION_MARGIN"),
        "fp_lo": fp_lo,
        "fp_max": fp_max,
        "max_salts": max_salts,
        "min_sentences": env_int("WATERMARK_MIN_SENTENCES"),
        "max_sentences": env_int("WATERMARK_MAX_SENTENCES"),
        "min_words": env_int("WATERMARK_MIN_WORDS"),
        "max_words": env_int("WATERMARK_MAX_WORDS"),
        "candidates_per_fact": env_int("WATERMARK_CANDIDATES_PER_FACT"),
        "require_mandatory_facts": env_bool("WATERMARK_REQUIRE_MANDATORY_FACTS"),
        "carrier_seed": env_text("SWEGYM_CARRIER_SELECTION_SEED"),
        "carrier_count": carrier_count,
        "run_limit": limit,
        "negative_pool": "fixed_cross_model_leave_one_out",
        "cross_validation": False,
        "models": {
            "facts": env_text("WATERMARK_FACT_MODEL"),
            "candidates": env_text("WATERMARK_CANDIDATE_MODEL"),
            "negative": env_text("WATERMARK_NEGATIVE_MODEL"),
        },
    }
    manifest = {
        "created_at": _now(),
        "candidates": str(candidates_path.resolve()),
        "carrier_record_ids": [row["record_id"] for row in carriers],
        "carrier_instance_ids": [row["instance_id"] for row in carriers],
        "run_record_ids": [row["record_id"] for row in run_rows],
        "config": config,
    }
    manifest_path = output_dir / "manifest.json"
    if manifest_path.exists():
        existing_manifest = _read_json(manifest_path)
        if _manifest_signature(existing_manifest) != _manifest_signature(manifest):
            raise ValueError("v3.1 manifest differs; use a new output directory")
        manifest["created_at"] = existing_manifest.get(
            "created_at", manifest["created_at"]
        )
    _write_json(manifest_path, manifest)
    _write_jsonl(output_dir / "selection.jsonl", carriers)

    fact_client = _client("WATERMARK_FACT")
    candidate_client = _client("WATERMARK_CANDIDATE")
    negative_client = _client("WATERMARK_NEGATIVE")

    def prepare_item(row: Mapping[str, Any]) -> None:
        key = row["record_id"]
        facts_path = items_dir / key / "facts.json"
        candidates_path = items_dir / key / "candidates.json"
        if facts_path.is_file() and candidates_path.is_file():
            return
        facts = _extract_facts(fact_client, row)
        _write_json(facts_path, facts)
        candidates = _generate_candidates(candidate_client, facts)
        _write_json(candidates_path, candidates)

    preparation_errors: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(prepare_item, row): row for row in run_rows}
        for future in as_completed(futures):
            row = futures[future]
            try:
                future.result()
            except (OSError, RuntimeError, TypeError, ValueError) as error:
                preparation_errors[row["record_id"]] = f"{type(error).__name__}: {error}"
                print(f"{row['record_id']} preparation_failed: {error}", flush=True)
            else:
                print(f"{row['record_id']} prepared", flush=True)

    prepared_rows = [
        row
        for row in run_rows
        if row["record_id"] not in preparation_errors
    ]

    def prepare_negative(row: Mapping[str, Any]) -> None:
        key = row["record_id"]
        path = items_dir / key / "negative.json"
        if path.is_file():
            return
        result = _generate_negative(negative_client, row)
        _write_json(path, result)

    negative_errors: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(prepare_negative, row): row
            for row in prepared_rows
        }
        for future in as_completed(futures):
            row = futures[future]
            try:
                future.result()
            except (OSError, RuntimeError, TypeError, ValueError) as error:
                negative_errors[row["record_id"]] = f"{type(error).__name__}: {error}"
                print(f"{row['record_id']} negative_failed: {error}", flush=True)
            else:
                print(f"{row['record_id']} negative_ready", flush=True)

    eligible_rows = [
        row
        for row in prepared_rows
        if row["record_id"] not in negative_errors
    ]
    eligible_ids = {row["record_id"] for row in eligible_rows}

    encoder = BGEEncoder(
        model_name=env_text("WATERMARK_EMBEDDING_MODEL"),
        device=env_text("WATERMARK_DEVICE"),
    )
    negative_vectors: dict[str, np.ndarray] = {}
    for row in eligible_rows:
        key = row["record_id"]
        path = items_dir / key / "negative.json"
        if not path.is_file():
            continue
        response = _read_json(path)["response"]
        sentences = _encode_sentences(encoder, response)
        negative_vectors[key] = np.mean(sentences, axis=0)

    message = env_text("WATERMARK_MESSAGE")
    message_bits = encode_watermark_bits(
        message,
        env_text("WATERMARK_KEY_SECRET"),
        env_int("WATERMARK_CODE_MODULUS"),
    )
    key_query = env_text("WATERMARK_KEY_QUERY")
    key_response = env_text("WATERMARK_KEY_RESPONSE")
    min_sentences = env_int("WATERMARK_MIN_SENTENCES")
    max_sentences = env_int("WATERMARK_MAX_SENTENCES")
    min_words = env_int("WATERMARK_MIN_WORDS")
    max_words = env_int("WATERMARK_MAX_WORDS")
    require_mandatory = env_bool("WATERMARK_REQUIRE_MANDATORY_FACTS")
    milp_time_limit = env_float("WATERMARK_MILP_TIME_LIMIT_SECONDS")

    results: list[dict[str, Any]] = []
    for row in run_rows:
        key = row["record_id"]
        result_path = items_dir / key / "result.json"
        expected_pool_ids = sorted(
            record_id
            for record_id in negative_vectors
            if record_id != key
        )
        if result_path.is_file():
            cached_result = _read_json(result_path)
            if _result_is_reusable(
                cached_result,
                expected_negative_pool_record_ids=expected_pool_ids,
                fp_max=fp_max,
            ):
                results.append(cached_result)
                continue
        base_result = {
            "record_id": key,
            "instance_id": row["instance_id"],
            "source_row": row.get("source_row"),
            "selection_rank": row.get("selection_rank"),
            "method_version": method_version,
            "original_response": row["response"],
            "negative_pool_record_ids": expected_pool_ids,
        }
        if key in preparation_errors:
            result = {**base_result, "status": "preparation_failed", "reason": preparation_errors[key]}
            results.append(result)
            print(f"{key} preparation_failed", flush=True)
            continue
        if key in negative_errors:
            result = {**base_result, "status": "negative_failed", "reason": negative_errors[key]}
            results.append(result)
            print(f"{key} negative_failed", flush=True)
            continue
        item_dir = items_dir / key
        try:
            facts_payload = _read_json(item_dir / "facts.json")
            candidates_payload = _read_json(item_dir / "candidates.json")
            facts = facts_payload["facts"]
            mandatory_ids = set(facts_payload["mandatory"])
            candidate_texts: list[str] = []
            owner: list[str] = []
            word_counts: list[int] = []
            category_by_fact = {fact["id"]: fact["category"] for fact in facts}
            for fact in facts:
                for text in candidates_payload["candidates"].get(fact["id"], []):
                    candidate_texts.append(text)
                    owner.append(fact["id"])
                    word_counts.append(len(text.split()))
            if len(candidate_texts) < min_sentences:
                raise ValueError("not enough candidate sentences")
            fact_ids = [fact["id"] for fact in facts if fact["id"] in set(owner)]
            sentence_embeddings = np.asarray(
                encoder.encode_many(candidate_texts), dtype=np.float64
            )
            query_embedding = np.asarray(
                encoder.encode(row["problem_statement"]), dtype=np.float64
            )
            selected_bit = select_bit_index(
                query_embedding, key_query, len(message_bits)
            )
            encoded_code = message_bits[selected_bit]
            original_embeddings = _encode_sentences(encoder, row["response"])
            original_normals = derive_plane_normals(
                encoded_code,
                key_response,
                env_int("WATERMARK_CODE_MODULUS"),
                plane_count=len(target_signs),
                salt=None,
            )
            original_margin, original_signs = _signed_margin(
                original_embeddings, original_normals, target_signs
            )
            original_fp, negative_count = _fp_rate(
                negative_vectors,
                key,
                original_normals,
                target_signs,
                fp_lo,
            )
            result = {
                **base_result,
                "selected_bit": selected_bit,
                "encoded_code": encoded_code,
                "original_margin": round(original_margin, 8),
                "original_signs": original_signs,
                "original_fp": round(original_fp, 8),
                "negative_pool_size": negative_count,
                "fact_count": len(facts),
                "mandatory_fact_count": len(mandatory_ids),
                "candidate_count": len(candidate_texts),
                "models": config["models"],
                "model_usage": {
                    "facts": facts_payload.get("usage"),
                    "candidates": candidates_payload.get("usage"),
                    "negative": _read_json(item_dir / "negative.json").get("usage"),
                },
            }
            if original_margin >= target_margin and original_fp <= fp_max:
                result.update(
                    status="original_hit",
                    response=row["response"],
                    salt=None,
                    salt_attempts=0,
                    margin_true=round(original_margin, 8),
                    signs=original_signs,
                    fp_sel=round(original_fp, 8),
                )
                _write_json(result_path, result)
                results.append(result)
                print(f"{key} original_hit margin={original_margin:.4f}", flush=True)
                continue

            chosen: dict[str, Any] | None = None
            salt_attempts = 0
            for salt in [None] + list(range(1, max_salts + 1)):
                salt_attempts += 1
                normals = derive_plane_normals(
                    encoded_code,
                    key_response,
                    env_int("WATERMARK_CODE_MODULUS"),
                    plane_count=len(target_signs),
                    salt=salt,
                )
                fp, _ = _fp_rate(
                    negative_vectors,
                    key,
                    normals,
                    target_signs,
                    fp_lo,
                )
                if fp > fp_max:
                    continue
                projections = sentence_embeddings @ normals.T
                signed_projections = np.asarray(
                    [
                        [float(value) * (1.0 if sign == "+" else -1.0)
                         for value, sign in zip(row_values, target_signs, strict=True)]
                        for row_values in projections
                    ],
                    dtype=np.float64,
                ).T
                milp_margin, selected_indices, sentence_count = _solve_selection(
                    signed_projections,
                    np.asarray(word_counts, dtype=np.float64),
                    owner,
                    fact_ids,
                    mandatory_ids,
                    require_mandatory=require_mandatory,
                    min_sentences=min_sentences,
                    max_sentences=max_sentences,
                    min_words=min_words,
                    max_words=max_words,
                    time_limit=milp_time_limit,
                )
                if (
                    milp_margin is None
                    or sentence_count is None
                    or milp_margin < target_margin
                ):
                    continue
                ordered = sorted(
                    selected_indices,
                    key=lambda index: (
                        CAT_RANK.get(category_by_fact.get(owner[index], "other"), 5),
                        index,
                    ),
                )
                final_text = " ".join(candidate_texts[index] for index in ordered)
                final_embeddings = _encode_sentences(encoder, final_text)
                final_margin, final_signs = _signed_margin(
                    final_embeddings, normals, target_signs
                )
                if final_margin < target_margin:
                    continue
                selected_facts = [owner[index] for index in ordered]
                mandatory_coverage = (
                    len(mandatory_ids.intersection(selected_facts))
                    / len(mandatory_ids)
                    if mandatory_ids
                    else 1.0
                )
                chosen = {
                    "salt": salt,
                    "salt_attempts": salt_attempts,
                    "margin_true": round(final_margin, 8),
                    "signs": final_signs,
                    "fp_sel": round(fp, 8),
                    "milp_margin": round(milp_margin, 8),
                    "sentence_count": sentence_count,
                    "word_count": sum(word_counts[index] for index in ordered),
                    "selected_fact_ids": selected_facts,
                    "mandatory_coverage": round(mandatory_coverage, 6),
                    "response": final_text,
                    "status": "constructed_hit",
                }
                break
            if chosen is None:
                result.update(
                    status="no_salt",
                    salt_attempts=salt_attempts,
                    reason="no salt satisfied target margin and negative-pool FP gate",
                )
            else:
                result.update(chosen)
            _write_json(result_path, result)
            results.append(result)
            print(
                f"{key} {result['status']} salt={result.get('salt')} "
                f"margin={result.get('margin_true')}",
                flush=True,
            )
        except (OSError, RuntimeError, TypeError, ValueError) as error:
            result = {
                **base_result,
                "status": "local_error",
                "reason": f"{type(error).__name__}: {error}",
            }
            _write_json(result_path, result)
            results.append(result)
            print(f"{key} local_error: {error}", flush=True)

    ordered_by_id = {row["record_id"]: row for row in results}
    ordered_results = [
        ordered_by_id[row["record_id"]]
        for row in run_rows
        if row["record_id"] in ordered_by_id
    ]
    _write_jsonl(output_dir / "results.jsonl", ordered_results)
    outcomes = Counter(result["status"] for result in ordered_results)
    accepted = [
        result
        for result in ordered_results
        if result["status"] in {"original_hit", "constructed_hit"}
    ]
    terminal_statuses = {"original_hit", "constructed_hit", "no_salt"}
    terminal_count = sum(
        result["status"] in terminal_statuses
        for result in ordered_results
    )
    margins = [
        float(result["margin_true"])
        for result in accepted
        if result.get("margin_true") is not None
    ]
    summary = {
        "method_version": method_version,
        "requested_carriers": carrier_count,
        "run_count": len(run_rows),
        "eligible_count": len(eligible_rows),
        "terminal_count": terminal_count,
        "dropped_count": len(run_rows) - terminal_count,
        "completed": len(ordered_results),
        "outcomes": dict(outcomes),
        "accepted": len(accepted),
        "acceptance_rate": len(accepted) / len(ordered_results) if ordered_results else 0.0,
        "acceptance_rate_eligible": (
            len(accepted) / len(eligible_ids) if eligible_ids else 0.0
        ),
        "salt_none_accepted": sum(result.get("salt") is None for result in accepted),
        "salts_used": dict(
            Counter(
                str(result.get("salt"))
                for result in accepted
                if result.get("salt") is not None
            )
        ),
        "margin_true": {
            "min": min(margins) if margins else None,
            "median": float(np.median(margins)) if margins else None,
            "mean": float(np.mean(margins)) if margins else None,
        },
        "cross_validation": False,
        "negative_pool_policy": "fixed_cross_model_leave_one_out",
        "finished_at": _now(),
    }
    _write_json(output_dir / "summary.json", summary)
    return summary
