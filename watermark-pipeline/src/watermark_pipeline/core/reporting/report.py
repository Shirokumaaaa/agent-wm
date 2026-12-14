"""Write machine-readable per-trigger evidence and a concise Markdown report."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, is_dataclass
from enum import Enum
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


def write_report(report: dict[str, Any], output_dir: Path) -> None:
    """Write summary, per-trigger results, key evidence, and a Markdown summary.

    ``report`` accepts ``summary`` (the aggregate mapping), optional ``manifest``,
    and optional ``results`` (a sequence of ``SampleResult`` objects or mappings).
    """
    if not isinstance(report, Mapping):
        raise TypeError("report must be a mapping")
    output_dir.mkdir(parents=True, exist_ok=True)

    summary = report.get("summary", {})
    if not isinstance(summary, Mapping):
        raise ValueError("report.summary must be a mapping")
    results = report.get("results", ())
    if not isinstance(results, Sequence) or isinstance(results, (str, bytes, bytearray)):
        raise ValueError("report.results must be a sequence")

    normalized_results = [_result_mapping(result) for result in results]
    _write_json(output_dir / "summary.json", _jsonable(dict(summary)))
    _write_jsonl(output_dir / "trigger_results.jsonl", normalized_results)
    _write_jsonl(
        output_dir / "key_evidence.jsonl",
        [_key_evidence(result) for result in normalized_results],
    )
    _write_jsonl(
        output_dir / "hit_list.jsonl",
        [result for result in normalized_results if result.get("hit") is True],
    )
    _write_text_atomic(output_dir / "report.md", _markdown_summary(summary))

    manifest = report.get("manifest")
    if manifest is not None:
        if not isinstance(manifest, Mapping):
            raise ValueError("report.manifest must be a mapping when provided")
        _write_json(output_dir / "manifest.json", _jsonable(dict(manifest)))


def _result_mapping(result: Any) -> dict[str, Any]:
    if is_dataclass(result) and not isinstance(result, type):
        value = asdict(result)
    elif isinstance(result, Mapping):
        value = dict(result)
    else:
        raise ValueError("each report result must be a dataclass or mapping")
    if not isinstance(value, dict):
        raise ValueError("each report result must serialize to a mapping")
    return _jsonable(value)


def _key_evidence(result: Mapping[str, Any]) -> dict[str, Any]:
    fields = (
        "task_id",
        "run_status",
        "outcome_status",
        "hit",
        "selected_index",
        "encoded_code",
        "key_components",
        "predicate_value",
        "reason",
        "observed_signs",
        "target_signs",
        "plane_scores",
        "plane_margins",
        "plane_target_margins",
        "margin_satisfied",
        "sentence_count",
        "sentence_target_margins",
        "rewrite_attempts",
        "rewrite_rounds",
        "rewrite_trace",
    )
    return {field: result.get(field) for field in fields}


def _write_json(path: Path, payload: Any) -> None:
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    _write_text_atomic(path, text)


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    text = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
        for row in rows
    )
    _write_text_atomic(path, text)


def _write_text_atomic(path: Path, text: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def _jsonable(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return _jsonable(asdict(value))
    if isinstance(value, Enum):
        return _jsonable(value.value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, set):
        return sorted(_jsonable(item) for item in value)
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("report cannot contain NaN or infinite numeric values")
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, bytes):
        raise TypeError("raw bytes are not reportable; provide a digest or text form")
    raise TypeError(f"unsupported report value type: {type(value).__name__}")


def _markdown_summary(summary: Mapping[str, Any]) -> str:
    if "generation_success_count" in summary:
        return "\n".join(
            [
                "# Semantic watermark generation report",
                "",
                f"- Input trajectories: {summary.get('sample_count', 0)}",
                f"- Accepted into the watermarked dataset: {summary.get('generation_success_count', 0)}",
                f"- Rejected: {summary.get('generation_rejected_count', 0)}",
                f"- Generation success rate: {_format_rate(summary.get('generation_success_rate'))}",
                "",
                "The detection null-model comparison is not applicable because candidate selection uses embedding feedback.",
                "",
            ]
        )

    null_model = summary.get("null_model", {})
    if not isinstance(null_model, Mapping):
        null_model = {}
    total = summary.get("sample_count", 0)
    eligible = summary.get("eligible_count", 0)
    hits = summary.get("hit_count", 0)
    coverage = _format_rate(summary.get("coverage"))
    trigger_rate = _format_rate(summary.get("conditional_trigger_rate"))
    trigger_interval = _format_interval(
        summary.get("conditional_trigger_rate_95ci")
    )
    end_to_end = _format_rate(summary.get("end_to_end_trigger_rate"))
    null_rate = _format_rate(null_model.get("expected_hit_probability"))
    p_value = _format_number(null_model.get("one_sided_binomial_p_value"))
    significant = null_model.get("statistically_above_null")

    if significant is True:
        conclusion = "The observed conditional trigger rate is statistically above the uniform null model."
    elif p_value == "n/a":
        conclusion = "There are no eligible outcomes for a null-model comparison."
    else:
        conclusion = "The observed rate is not statistically above the uniform null model at the configured 0.05 level."

    return "\n".join(
        [
            "# Watermark detection report",
            "",
            f"- Samples: {total}",
            f"- Eligible outcomes: {eligible}",
            f"- Hits: {hits}",
            f"- Outcome coverage: {coverage}",
            f"- Conditional trigger rate: {trigger_rate}",
            f"- Conditional trigger rate 95% interval: {trigger_interval}",
            f"- End-to-end trigger rate: {end_to_end}",
            f"- Uniform null hit rate: {null_rate}",
            f"- One-sided binomial p-value: {p_value}",
            "",
            f"Conclusion: {conclusion}",
            "",
        ]
    )


def _format_rate(value: Any) -> str:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{value:.2%}"
    return "n/a"


def _format_number(value: Any) -> str:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{value:.6g}"
    return "n/a"


def _format_interval(value: Any) -> str:
    if (
        isinstance(value, Sequence)
        and not isinstance(value, (str, bytes, bytearray))
        and len(value) == 2
        and all(isinstance(item, (int, float)) for item in value)
    ):
        return f"{value[0]:.2%}–{value[1]:.2%}"
    return "n/a"
