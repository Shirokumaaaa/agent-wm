"""Command workflows for semantic-hyperplane watermarking and detection."""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from .config import load_config
from .contracts import SampleResult
from .detection.aggregate import summarize
from .detection.semantic_hyperplane import (
    evaluate_sentence_embeddings,
)
from .embeddings.bge import BGEEncoder, DEFAULT_MODEL_NAME, MAX_SEQUENCE_LENGTH
from .reporting.report import write_report
from .response_rewriter import OpenAICompatibleRewriter, load_rewriter_profile
from .runtime_config import env_relpath, load_repo_env
from .sentence_segmentation import SentenceSpan, split_response_sentences
from .semantic_records import (
    extract_query_response,
    get_field,
    load_records,
    set_field,
    write_jsonl_new,
)

MAX_REWRITE_ROUNDS = 64


class ResponseEmbeddingLimitError(ValueError):
    pass


def run_semantic_watermark(config_path: Path) -> tuple[Path, Path]:
    config, section, paths = _load_semantic_config(config_path, mode="watermark")
    input_path, output_path, report_dir = paths
    _preflight_destinations(input_path, output_path, report_dir)
    rows = load_records(input_path, str(section.get("input_format", "auto")))
    if not rows:
        raise ValueError("semantic watermark input contains no records")
    _validate_unique_task_ids(rows, section)

    encoder = _encoder(section)
    rewriter, max_rounds, top_k_sentences, candidate_count = _rewriter(section)
    message = _message(section)
    result_rows: list[dict[str, Any]] = []
    results: list[SampleResult] = []
    query_field = _required_text(section, "query_field")
    response_field = _required_text(section, "response_field")
    trajectory_field = _optional_text(section.get("trajectory_path_field"))
    original_field = _optional_text(section.get("original_response_field")) or "original_response"
    metadata_field = _optional_text(section.get("metadata_field")) or "watermark_metadata"
    status_field = _optional_text(section.get("status_field")) or "run_status"

    for row_index, source_row in enumerate(rows):
        row = dict(source_row)
        task_id = _task_id(row, section, row_index)
        query, original_response, response_source = extract_query_response(
            row,
            query_field=query_field,
            response_field=response_field,
            trajectory_path_field=trajectory_field,
            base_dir=input_path.parent,
        )
        try:
            sentence_spans = _response_spans(original_response, section, encoder)
        except ResponseEmbeddingLimitError as error:
            results.append(
                SampleResult(
                    task_id=task_id,
                    run_status=_status(get_field(row, status_field), "dataset"),
                    outcome_status="generation_rejected",
                    hit=None,
                    reason=str(error),
                )
            )
            continue
        query_embedding = encoder.encode(query)
        response = original_response
        (
            response,
            sentence_spans,
            sentence_embeddings,
            evaluation,
            rewrite_rounds,
            rewrite_calls,
            rewrite_trace,
            stop_reason,
        ) = _rewrite_response(
            section=section,
            message=message,
            encoder=encoder,
            query=query,
            query_embedding=query_embedding,
            response=response,
            spans=sentence_spans,
            rewriter=rewriter,
            max_rounds=max_rounds,
            top_k_sentences=top_k_sentences,
            candidate_count=candidate_count,
        )
        accepted = _generation_acceptable(evaluation)
        if accepted:
            existing_original = get_field(row, original_field)
            if not isinstance(existing_original, str) or not existing_original.strip():
                set_field(row, original_field, original_response)
            set_field(row, response_field, response)
            set_field(
                row,
                metadata_field,
                {
                    "algorithm_version": "semantic-hyperplane-sentence-v2",
                    "selected_index": evaluation.selected_index,
                    "encoded_code": evaluation.encoded_code,
                    "target_signs": evaluation.target_signs,
                    "observed_signs": evaluation.signs,
                    "plane_scores": list(evaluation.projections),
                    "plane_margins": list(evaluation.margins),
                    "plane_target_margins": list(evaluation.target_margins),
                    "hit": evaluation.hit,
                    "margin_satisfied": evaluation.margin_satisfied,
                    "sentence_count": len(sentence_spans),
                    "sentence_target_margins": [
                        [
                            projection
                            * (1.0 if sign == "+" else -1.0)
                            for projection, sign in zip(
                                sentence_projection,
                                evaluation.target_signs,
                                strict=True,
                            )
                        ]
                        for sentence_projection in evaluation.sentence_projections
                    ],
                    "rewrite_rounds": rewrite_rounds,
                    "rewrite_attempts": rewrite_calls,
                    "rewrite_trace": rewrite_trace,
                    "response_source": response_source,
                },
            )
        result = _sample_result(
            task_id=task_id,
            run_status=_status(get_field(row, status_field), "dataset"),
            evaluation=evaluation,
            attempts=rewrite_calls,
            rewrite_rounds=rewrite_rounds,
            sentence_count=len(sentence_spans),
            rewrite_trace=tuple(rewrite_trace),
            outcome_status=(
                "generation_accepted" if accepted else "generation_rejected"
            ),
            include_hit=False,
            reason=_generation_reason(
                evaluation,
                rewriter_enabled=rewriter is not None,
                max_rounds=max_rounds,
                stop_reason=stop_reason,
            ),
        )
        if accepted:
            result_rows.append(row)
        results.append(result)

    write_jsonl_new(output_path, result_rows)
    _write_semantic_report(
        results,
        report_dir,
        config,
        section,
        input_path,
        workflow="watermark",
    )
    return output_path, report_dir


def run_semantic_detection(config_path: Path) -> Path:
    config, section, paths = _load_semantic_config(config_path, mode="detect")
    input_path, _, report_dir = paths
    _preflight_destinations(input_path, None, report_dir)
    rows = load_records(input_path, str(section.get("input_format", "auto")))
    if not rows:
        raise ValueError("semantic detection input contains no records")
    _validate_unique_task_ids(rows, section)

    encoder = _encoder(section)
    message = _message(section)
    query_field = _required_text(section, "query_field")
    response_field = _required_text(section, "response_field")
    trajectory_field = _optional_text(section.get("trajectory_path_field"))
    status_field = _optional_text(section.get("status_field")) or "run_status"
    results: list[SampleResult] = []

    for row_index, row in enumerate(rows):
        task_id = _task_id(row, section, row_index)
        try:
            query, response, source = extract_query_response(
                row,
                query_field=query_field,
                response_field=response_field,
                trajectory_path_field=trajectory_field,
                base_dir=input_path.parent,
            )
            sentence_spans = _response_spans(response, section, encoder)
            query_embedding = encoder.encode(query)
            sentence_embeddings = encoder.encode_many(
                [span.text for span in sentence_spans]
            )
            evaluation = _evaluate(
                section, message, query_embedding, sentence_embeddings
            )
            results.append(
                _sample_result(
                    task_id=task_id,
                    run_status=_status(get_field(row, status_field), "dataset"),
                    evaluation=evaluation,
                    attempts=0,
                    rewrite_rounds=0,
                    sentence_count=len(sentence_spans),
                    reason=f"detected from {source}",
                )
            )
        except (OSError, TypeError, ValueError, RuntimeError) as error:
            results.append(
                SampleResult(
                    task_id=task_id,
                    run_status=_status(get_field(row, status_field), "dataset"),
                    outcome_status="unavailable",
                    hit=None,
                    reason=str(error),
                )
            )

    _write_semantic_report(
        results,
        report_dir,
        config,
        section,
        input_path,
        workflow="detect",
    )
    return report_dir


def _load_semantic_config(
    config_path: Path, *, mode: str
) -> tuple[dict[str, Any], Mapping[str, Any], tuple[Path, Path, Path]]:
    load_repo_env()
    config_path = config_path.expanduser().resolve()
    config = load_config(config_path)
    section = config.get("semantic_hyperplane")
    if not isinstance(section, Mapping):
        raise ValueError("configuration must contain a [semantic_hyperplane] table")
    rewriter = section.get("rewriter", {})
    if mode == "watermark" and isinstance(rewriter, Mapping) and "profile" in rewriter:
        local = dict(rewriter)
        profile_path = _resolve_path(_required_text(local, "profile"), config_path.parent)
        del local["profile"]
        section = {**section, "rewriter": {**load_rewriter_profile(profile_path), **local}}
    section = _apply_environment_overrides(section)
    input_path = _configured_path(section, "input_file", config_path.parent)
    if mode == "watermark":
        output_path = _configured_path(section, "output_file", config_path.parent)
        default_report = output_path.with_suffix("").with_name(
            output_path.with_suffix("").name + ".report"
        )
    else:
        output_path = Path()
        default_report = input_path.with_suffix("").with_name(
            input_path.with_suffix("").name + ".semantic-report"
        )
    report_value = section.get("report_dir")
    report_dir = (
        _resolve_path(str(report_value), config_path.parent)
        if isinstance(report_value, str) and report_value.strip()
        else default_report
    )
    _validate_semantic_section(section)
    return config, section, (input_path, output_path, report_dir)


def _has_environment(name: str) -> bool:
    return name in os.environ and bool(os.environ[name].strip())


def _environment_bool(name: str) -> bool:
    value = os.environ[name].strip().lower()
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"environment variable {name} must be a boolean, got {value!r}")


def _apply_environment_overrides(
    section: Mapping[str, Any],
) -> dict[str, Any]:
    """Apply repository .env values as the single source of watermark configuration."""
    result = dict(section)
    text_fields = {
        "watermark_message": "WATERMARK_MESSAGE",
        "target_signs": "WATERMARK_TARGET_SIGNS",
        "embedding_model": "WATERMARK_EMBEDDING_MODEL",
        "device": "WATERMARK_DEVICE",
        "key_secret": "WATERMARK_KEY_SECRET",
        "key_query": "WATERMARK_KEY_QUERY",
        "key_response": "WATERMARK_KEY_RESPONSE",
        "id_field": "WATERMARK_ID_FIELD",
        "query_field": "WATERMARK_QUERY_FIELD",
        "response_field": "WATERMARK_RESPONSE_FIELD",
    }
    for field, name in text_fields.items():
        if _has_environment(name):
            result[field] = os.environ[name]
    integer_fields = {
        "code_modulus": "WATERMARK_CODE_MODULUS",
    }
    for field, name in integer_fields.items():
        if _has_environment(name):
            result[field] = int(os.environ[name])
    if _has_environment("WATERMARK_MIN_MARGIN"):
        result["min_margin"] = float(os.environ["WATERMARK_MIN_MARGIN"])
    if _has_environment("WATERMARK_REJECT_OVERLONG_RESPONSE_SPANS"):
        result["reject_overlong_response_spans"] = _environment_bool(
            "WATERMARK_REJECT_OVERLONG_RESPONSE_SPANS"
        )
    for field, name in {
        "input_file": "WATERMARK_INPUT_FILE",
        "output_file": "WATERMARK_OUTPUT_FILE",
        "report_dir": "WATERMARK_REPORT_DIR",
    }.items():
        if _has_environment(name):
            result[field] = str(env_relpath(name))

    rewriter = dict(result.get("rewriter", {}))
    if _has_environment("WATERMARK_REWRITER_ENABLED"):
        rewriter["enabled"] = _environment_bool("WATERMARK_REWRITER_ENABLED")
    for field, name in {
        "base_url": "WATERMARK_REWRITER_BASE_URL",
        "model": "WATERMARK_REWRITER_MODEL",
        "api_key_env": "WATERMARK_REWRITER_API_KEY_ENV",
    }.items():
        if _has_environment(name):
            rewriter[field] = os.environ[name]
    for field, name, cast in (
        ("temperature", "WATERMARK_REWRITER_TEMPERATURE", float),
        ("max_tokens", "WATERMARK_REWRITER_MAX_TOKENS", int),
        ("timeout_seconds", "WATERMARK_REWRITER_TIMEOUT_SECONDS", float),
        ("max_rounds", "WATERMARK_MAX_ROUNDS", int),
        ("top_k_sentences", "WATERMARK_TOP_K_SENTENCES", int),
        ("candidates_per_sentence", "WATERMARK_CANDIDATES_PER_SENTENCE", int),
    ):
        if _has_environment(name):
            rewriter[field] = cast(os.environ[name])
    result["rewriter"] = rewriter
    return result


def _validate_semantic_section(section: Mapping[str, Any]) -> None:
    _required_text(section, "watermark_message")
    message = str(section["watermark_message"])
    if any(bit not in "01" for bit in message):
        raise ValueError("watermark_message must contain only '0' and '1'")
    if _has_environment("WATERMARK_BIT_LENGTH"):
        expected_length = int(os.environ["WATERMARK_BIT_LENGTH"])
        if len(message) != expected_length:
            raise ValueError(
                "WATERMARK_MESSAGE length must equal WATERMARK_BIT_LENGTH "
                f"({len(message)} != {expected_length})"
            )
    for name in ("key_secret", "key_query", "key_response"):
        _required_text(section, name)
    _positive_integer(section.get("code_modulus"), "code_modulus")
    _required_text(section, "query_field")
    _required_text(section, "response_field")
    if not isinstance(section.get("reject_overlong_response_spans", False), bool):
        raise ValueError("reject_overlong_response_spans must be a boolean")
    signs = _required_text(section, "target_signs")
    if not 1 <= len(signs) <= 256 or any(sign not in "+-" for sign in signs):
        raise ValueError("target_signs must contain 1 to 256 '+'/'-' characters")
    margin = section.get("min_margin")
    if margin is not None and (
        isinstance(margin, bool)
        or not isinstance(margin, (int, float))
        or not math.isfinite(float(margin))
        or margin < 0
        or margin > 1
    ):
        raise ValueError("min_margin must be a finite number in [0, 1] when set")
    rewrite = section.get("rewriter", {})
    if not isinstance(rewrite, Mapping):
        raise ValueError("[semantic_hyperplane.rewriter] must be a table")
    enabled = rewrite.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError("rewriter.enabled must be a boolean")
    if enabled:
        _required_text(rewrite, "base_url")
        _required_text(rewrite, "model")
        api_key_env = rewrite.get("api_key_env")
        if api_key_env is not None and (
            not isinstance(api_key_env, str) or not api_key_env.strip()
        ):
            raise ValueError("rewriter.api_key_env must be a non-empty environment variable name")
    max_rounds = rewrite.get("max_rounds", 10)
    if (
        isinstance(max_rounds, bool)
        or not isinstance(max_rounds, int)
        or not 0 <= max_rounds <= MAX_REWRITE_ROUNDS
    ):
        raise ValueError(f"rewriter.max_rounds must be an integer in [0, {MAX_REWRITE_ROUNDS}]")
    _positive_integer(rewrite.get("top_k_sentences", 3), "rewriter.top_k_sentences")
    candidate_count = rewrite.get("candidates_per_sentence", 4)
    if (
        isinstance(candidate_count, bool)
        or not isinstance(candidate_count, int)
        or not 1 <= candidate_count <= 16
    ):
        raise ValueError("rewriter.candidates_per_sentence must be in [1, 16]")


def _encoder(section: Mapping[str, Any]) -> BGEEncoder:
    return BGEEncoder(
        model_name=str(section.get("embedding_model", DEFAULT_MODEL_NAME)),
        device=str(section.get("device", "cpu")),
    )


def _rewriter(
    section: Mapping[str, Any],
) -> tuple[OpenAICompatibleRewriter | None, int, int, int]:
    rewrite_config = section.get("rewriter", {})
    if not isinstance(rewrite_config, Mapping):
        rewrite_config = {}
    rewriter = (
        OpenAICompatibleRewriter(rewrite_config)
        if rewrite_config.get("enabled", False)
        else None
    )
    return (
        rewriter,
        int(rewrite_config.get("max_rounds", 10)),
        int(rewrite_config.get("top_k_sentences", 3)),
        int(rewrite_config.get("candidates_per_sentence", 4)),
    )


def _evaluate(
    section: Mapping[str, Any],
    message: str,
    query_embedding: Any,
    sentence_embeddings: Any,
):
    return evaluate_sentence_embeddings(
        query_embedding=query_embedding,
        sentence_embeddings=sentence_embeddings,
        message=message,
        key_secret=str(section["key_secret"]),
        key_query=str(section["key_query"]),
        key_response=str(section["key_response"]),
        code_modulus=int(section["code_modulus"]),
        target_signs=_required_text(section, "target_signs"),
        min_margin=_optional_float(section.get("min_margin")),
    )


def _generation_acceptable(evaluation: Any) -> bool:
    return evaluation.hit and evaluation.margin_satisfied is not False


def _response_spans(
    response: str, section: Mapping[str, Any], encoder: BGEEncoder
) -> list[SentenceSpan]:
    spans = split_response_sentences(response)
    if section.get("reject_overlong_response_spans", False):
        for index, count in enumerate(encoder.token_counts([span.text for span in spans]), start=1):
            if count > MAX_SEQUENCE_LENGTH:
                raise ResponseEmbeddingLimitError(
                    f"response span {index} has {count} tokens; embedding limit is {MAX_SEQUENCE_LENGTH}"
                )
    return spans


def _rewrite_response(
    *,
    section: Mapping[str, Any],
    message: str,
    encoder: BGEEncoder,
    query: str,
    query_embedding: Any,
    response: str,
    spans: list[SentenceSpan],
    rewriter: OpenAICompatibleRewriter | None,
    max_rounds: int,
    top_k_sentences: int,
    candidate_count: int,
) -> tuple[str, list[SentenceSpan], np.ndarray, Any, int, int, list[dict[str, Any]], str | None]:
    embeddings = encoder.encode_many([span.text for span in spans])
    reject_overlong = section.get("reject_overlong_response_spans", False)
    evaluation = _evaluate(section, message, query_embedding, embeddings)
    threshold = _optional_float(section.get("min_margin")) or 0.0
    rewrite_rounds = 0
    rewrite_calls = 0
    rewrite_trace: list[dict[str, Any]] = []
    stop_reason: str | None = None

    if _generation_acceptable(evaluation) or rewriter is None or max_rounds == 0:
        return (
            response,
            spans,
            embeddings,
            evaluation,
            rewrite_rounds,
            rewrite_calls,
            rewrite_trace,
            stop_reason,
        )

    for round_number in range(1, max_rounds + 1):
        if _generation_acceptable(evaluation):
            break
        sentence_deficits = [
            _projection_shortfall(sentence_projection, evaluation.target_signs, threshold)
            for sentence_projection in evaluation.sentence_projections
        ]
        ranked_indices = sorted(
            (
                index
                for index, span in enumerate(spans)
                if span.rewritable and sentence_deficits[index] > 0
            ),
            key=lambda index: (-sentence_deficits[index], index),
        )
        if not ranked_indices:
            stop_reason = "no rewriteable sentence has a deficit from the target interval"
            break

        rewrite_rounds += 1
        round_trace: dict[str, Any] = {
            "round": round_number,
            "selected_sentence_indices": [index for index in ranked_indices[:top_k_sentences]],
            "accepted_sentence_indices": [],
            "candidate_requests": 0,
            "returned_candidates": 0,
            "overlong_candidates": 0,
        }
        for sentence_index in ranked_indices[:top_k_sentences]:
            if _generation_acceptable(evaluation):
                break
            spans = split_response_sentences(response)
            if sentence_index >= len(spans) or not spans[sentence_index].rewritable:
                continue
            span = spans[sentence_index]
            previous_sentence = (
                spans[sentence_index - 1].text if sentence_index > 0 else ""
            )
            next_sentence = (
                spans[sentence_index + 1].text
                if sentence_index + 1 < len(spans)
                else ""
            )
            plane_feedback = _plane_feedback(
                evaluation=evaluation,
                sentence_index=sentence_index,
                sentence_deficit=sentence_deficits[sentence_index],
                min_margin=threshold,
            )
            rewrite_calls += 1
            round_trace["candidate_requests"] += 1
            try:
                candidates = rewriter.rewrite_candidates(
                    query=query,
                    response=response,
                    sentence=span.text,
                    previous_sentence=previous_sentence,
                    next_sentence=next_sentence,
                    plane_feedback=plane_feedback,
                    target_signs=evaluation.target_signs,
                    attempt=round_number,
                    candidate_count=candidate_count,
                )
            except RuntimeError as error:
                stop_reason = f"sentence rewrite request failed: {error}"
                round_trace["error"] = stop_reason
                break
            round_trace["returned_candidates"] += len(candidates)
            baseline_shortfall = _evaluation_shortfall(evaluation, threshold)
            baseline_worst_margin = min(evaluation.target_margins)
            valid_candidates: list[tuple[str, str]] = []
            for candidate in candidates:
                candidate_spans = split_response_sentences(candidate)
                if len(candidate_spans) != 1 or not candidate_spans[0].rewritable:
                    continue
                candidate_text = candidate_spans[0].text
                proposed_response = (
                    response[:span.start] + candidate_text + response[span.end:]
                )
                proposed_spans = split_response_sentences(proposed_response)
                if (
                    len(proposed_spans) != len(spans)
                    or proposed_spans[sentence_index].text != candidate_text
                    or not proposed_spans[sentence_index].rewritable
                    or any(
                        (old.text, old.rewritable) != (new.text, new.rewritable)
                        for index, (old, new) in enumerate(zip(spans, proposed_spans))
                        if index != sentence_index
                    )
                ):
                    continue
                valid_candidates.append((candidate_text, proposed_response))
            if not valid_candidates:
                continue
            candidate_token_counts = encoder.token_counts(
                [candidate_text for candidate_text, _ in valid_candidates]
            )
            fitting_candidates = []
            for (candidate_text, _), token_count in zip(
                valid_candidates, candidate_token_counts, strict=True
            ):
                if reject_overlong and token_count > MAX_SEQUENCE_LENGTH:
                    round_trace["overlong_candidates"] += 1
                else:
                    fitting_candidates.append(candidate_text)
            if not fitting_candidates:
                continue
            candidate_embeddings = encoder.encode_many(fitting_candidates)
            best: tuple[tuple[float, float], str, np.ndarray, Any] | None = None
            for candidate_text, candidate_embedding in zip(
                fitting_candidates, candidate_embeddings, strict=True
            ):
                proposed_embeddings = embeddings.copy()
                proposed_embeddings[sentence_index] = candidate_embedding
                candidate_evaluation = _evaluate(
                    section, message, query_embedding, proposed_embeddings
                )
                candidate_shortfall = _evaluation_shortfall(
                    candidate_evaluation, threshold
                )
                candidate_worst_margin = min(candidate_evaluation.target_margins)
                if not _makes_progress(
                    candidate_shortfall,
                    candidate_worst_margin,
                    baseline_shortfall,
                    baseline_worst_margin,
                ):
                    continue
                score = (candidate_shortfall, -candidate_worst_margin)
                if best is None or score < best[0]:
                    best = (
                        score,
                        candidate_text,
                        candidate_embedding,
                        candidate_evaluation,
                    )

            if best is None:
                continue
            _, candidate_text, candidate_embedding, evaluation = best
            response = response[:span.start] + candidate_text + response[span.end:]
            embeddings[sentence_index] = candidate_embedding
            spans = split_response_sentences(response)
            round_trace["accepted_sentence_indices"].append(sentence_index)

        rewrite_trace.append(round_trace)
        if stop_reason is not None:
            break

    if not _generation_acceptable(evaluation) and stop_reason is None:
        stop_reason = f"target interval not reached within {max_rounds} rewrite rounds"
    return (
        response,
        spans,
        embeddings,
        evaluation,
        rewrite_rounds,
        rewrite_calls,
        rewrite_trace,
        stop_reason,
    )


def _projection_shortfall(
    projections: tuple[float, ...], target_signs: str, threshold: float
) -> float:
    return sum(
        max(0.0, threshold - projection * (1.0 if sign == "+" else -1.0))
        for projection, sign in zip(projections, target_signs, strict=True)
    )


def _evaluation_shortfall(evaluation: Any, threshold: float) -> float:
    return sum(max(0.0, threshold - margin) for margin in evaluation.target_margins)


def _makes_progress(
    candidate_shortfall: float,
    candidate_worst_margin: float,
    current_shortfall: float,
    current_worst_margin: float,
) -> bool:
    epsilon = 1e-9
    return candidate_shortfall < current_shortfall - epsilon or (
        abs(candidate_shortfall - current_shortfall) <= epsilon
        and candidate_worst_margin > current_worst_margin + epsilon
    )


def _plane_feedback(
    *,
    evaluation: Any,
    sentence_index: int,
    sentence_deficit: float,
    min_margin: float,
) -> list[dict[str, Any]]:
    sentence_projections = evaluation.sentence_projections[sentence_index]
    feedback: list[dict[str, Any]] = []
    for index, (projection, mean_margin, target_sign) in enumerate(
        zip(
            sentence_projections,
            evaluation.target_margins,
            evaluation.target_signs,
            strict=True,
        ),
        start=1,
    ):
        signed_projection = projection * (1.0 if target_sign == "+" else -1.0)
        feedback.append(
            {
                "plane": index,
                "target_side": target_sign,
                "sentence_target_projection": signed_projection,
                "mean_target_projection": mean_margin,
                "required_mean_projection": min_margin,
                "sentence_shortfall": max(0.0, min_margin - signed_projection),
                "total_sentence_shortfall": sentence_deficit,
            }
        )
    return feedback


def _sample_result(
    *,
    task_id: str,
    run_status: str,
    evaluation: Any,
    attempts: int,
    rewrite_rounds: int,
    sentence_count: int,
    rewrite_trace: tuple[Mapping[str, Any], ...] = (),
    reason: str,
    outcome_status: str = "available",
    include_hit: bool = True,
) -> SampleResult:
    return SampleResult(
        task_id=task_id,
        run_status=run_status,
        outcome_status=outcome_status,
        hit=evaluation.hit if include_hit else None,
        selected_index=evaluation.selected_index,
        encoded_code=str(evaluation.encoded_code),
        reason=reason,
        observed_signs=evaluation.signs,
        target_signs=evaluation.target_signs,
        plane_scores=evaluation.projections,
        plane_margins=evaluation.margins,
        plane_target_margins=evaluation.target_margins,
        margin_satisfied=evaluation.margin_satisfied,
        rewrite_attempts=attempts,
        rewrite_rounds=rewrite_rounds,
        sentence_count=sentence_count,
        sentence_target_margins=tuple(
            tuple(
                projection * (1.0 if sign == "+" else -1.0)
                for projection, sign in zip(
                    sentence_projection,
                    evaluation.target_signs,
                    strict=True,
                )
            )
            for sentence_projection in evaluation.sentence_projections
        ),
        rewrite_trace=rewrite_trace,
    )


def _write_semantic_report(
    results: list[SampleResult],
    report_dir: Path,
    config: Mapping[str, Any],
    section: Mapping[str, Any],
    input_path: Path,
    *,
    workflow: str,
) -> None:
    target_signs = _required_text(section, "target_signs")
    summary = summarize(results, modulus=1 << len(target_signs))
    if workflow == "watermark":
        accepted_count = sum(
            result.outcome_status == "generation_accepted" for result in results
        )
        summary["generation_success_count"] = accepted_count
        summary["generation_rejected_count"] = sum(
            result.outcome_status == "generation_rejected" for result in results
        )
        summary["generation_success_rate"] = (
            accepted_count / len(results) if results else None
        )
        null_model = summary.get("null_model")
        if isinstance(null_model, dict):
            null_model["applicable"] = False
            null_model["reason"] = (
                "generation candidates are selected using embedding feedback"
            )
    summary["algorithm"] = "semantic-hyperplane-sentence-v2"
    rewrite_config = section.get("rewriter", {})
    if not isinstance(rewrite_config, Mapping):
        rewrite_config = {}
    write_report(
        {
            "summary": summary,
            "results": results,
            "manifest": {
                "workflow": workflow,
                "algorithm_version": "semantic-hyperplane-sentence-v2",
                "input_file": str(input_path),
                "watermark_length": len(str(section["watermark_message"])),
                "code_modulus": int(section["code_modulus"]),
                "embedding_model": str(
                    section.get("embedding_model", DEFAULT_MODEL_NAME)
                ),
                "embedding_dimension": 384,
                "embedding_token_limit": MAX_SEQUENCE_LENGTH,
                "reject_overlong_response_spans": section.get("reject_overlong_response_spans", False),
                "plane_count": len(target_signs),
                "target_signs": target_signs,
                "min_margin": _optional_float(section.get("min_margin")),
                "sentence_aggregation": "mean of per-sentence signed projections",
                "rewrite_max_rounds": int(rewrite_config.get("max_rounds", 10)),
                "rewrite_top_k_sentences": int(
                    rewrite_config.get("top_k_sentences", 3)
                ),
                "rewrite_candidates_per_sentence": int(
                    rewrite_config.get("candidates_per_sentence", 4)
                ),
                "rewrite_model": rewrite_config.get("model"),
                "config_keys": sorted(str(key) for key in config.keys()),
            },
        },
        report_dir,
    )


def _configured_path(section: Mapping[str, Any], name: str, base_dir: Path) -> Path:
    value = _required_text(section, name)
    return _resolve_path(value, base_dir)


def _resolve_path(value: str, base_dir: Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve()


def _required_text(section: Mapping[str, Any], name: str) -> str:
    value = section.get(name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"[semantic_hyperplane].{name} must be non-empty text")
    return value.strip()


def _optional_text(value: Any) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() else None


def _optional_float(value: Any) -> float | None:
    return None if value is None else float(value)


def _positive_integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"[semantic_hyperplane].{name} must be a positive integer")
    return value


def _status(value: Any, default: str) -> str:
    return value if isinstance(value, str) and value else default


def _task_id(
    row: Mapping[str, Any], section: Mapping[str, Any], row_index: int
) -> str:
    field_name = str(section.get("id_field", "task_id"))
    value = get_field(row, field_name)
    return str(value) if value is not None else f"record-{row_index + 1}"


def _validate_unique_task_ids(
    rows: list[Mapping[str, Any]], section: Mapping[str, Any]
) -> None:
    seen: set[str] = set()
    for row_index, row in enumerate(rows):
        task_id = _task_id(row, section, row_index)
        if task_id in seen:
            raise ValueError(f"duplicate task id in semantic input: {task_id!r}")
        seen.add(task_id)


def _preflight_destinations(
    input_path: Path, output_path: Path | None, report_dir: Path
) -> None:
    input_path = input_path.resolve()
    if output_path is not None:
        output_path = output_path.resolve()
        if output_path == input_path:
            raise ValueError("semantic output_file must differ from input_file")
        if output_path.exists():
            raise ValueError(f"output file already exists: {output_path}")
    report_dir = report_dir.resolve()
    if report_dir in {input_path, output_path}:
        raise ValueError("report_dir must differ from input_file and output_file")
    if output_path is not None and (
        output_path in report_dir.parents or report_dir in output_path.parents
    ):
        raise ValueError("output_file and report_dir must not contain one another")
    for destination in (output_path, report_dir):
        if destination is None:
            continue
        parent = destination.parent
        while not parent.exists() and parent != parent.parent:
            parent = parent.parent
        if parent.exists() and not parent.is_dir():
            raise ValueError(f"destination parent is not a directory: {parent}")
    if report_dir.exists():
        if not report_dir.is_dir():
            raise ValueError(f"report path exists and is not a directory: {report_dir}")
        if any(report_dir.iterdir()):
            raise ValueError(f"report directory is not empty: {report_dir}")


def _generation_reason(
    evaluation: Any,
    *,
    rewriter_enabled: bool,
    max_rounds: int,
    stop_reason: str | None,
) -> str:
    if _generation_acceptable(evaluation):
        return "mean sentence projections satisfy the target signs and margin"
    if stop_reason:
        return stop_reason
    if not rewriter_enabled or max_rounds == 0:
        return "target condition not met; response rewriting was not attempted"
    return f"target condition not met within {max_rounds} rewrite rounds"


def _message(section: Mapping[str, Any]) -> str:
    return str(section["watermark_message"])
