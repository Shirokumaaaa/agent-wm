"""Evaluate one key material value against the configured watermark predicate."""

from typing import Any

from ..contracts import DetectionParameters, KeyMaterial, SampleResult, TaskRecord
from .bit_selection import select_bit
from .hashing import hash_to_int, resolve_key


def evaluate(
    task: TaskRecord,
    key: KeyMaterial,
    params: DetectionParameters,
    *,
    problem_key: str | None = None,
) -> SampleResult:
    """Evaluate ``H(K2 || Z || c_l) mod Np == target`` for one task."""
    if (
        isinstance(params.detection_modulus, bool)
        or not isinstance(params.detection_modulus, int)
        or params.detection_modulus < 1
    ):
        raise ValueError("detection_modulus must be a positive integer")
    if (
        isinstance(params.target, bool)
        or not isinstance(params.target, int)
        or not 0 <= params.target < params.detection_modulus
    ):
        raise ValueError("target must be an integer in [0, detection_modulus)")

    components = dict(key.components)
    run_status = _status(
        components.get("run_status", task.metadata.get("run_status")), "unknown"
    )
    outcome_status = _status(components.get("outcome_status"), "available")
    resolved_problem_key = (
        problem_key
        or task.problem_key
        or _optional_text(components.get("problem_key"))
    )
    if not resolved_problem_key:
        return SampleResult(
            task_id=task.task_id,
            run_status=run_status,
            outcome_status=outcome_status,
            hit=None,
            key_components=components,
            reason="problem key is unavailable",
        )

    selected_index, encoded_code = select_bit(resolved_problem_key, params)
    base_result = {
        "task_id": task.task_id,
        "run_status": run_status,
        "outcome_status": outcome_status,
        "hit": None,
        "selected_index": selected_index,
        "encoded_code": encoded_code,
        "key_components": components,
    }
    if outcome_status != "available" or not key.serialized:
        reason = _optional_text(components.get("reason")) or "outcome key is unavailable"
        return SampleResult(**base_result, reason=reason)

    predicate_key = resolve_key(params, "K2")
    predicate_value = hash_to_int(
        "predicate-v1",
        predicate_key,
        key.serialized,
        encoded_code.encode("ascii"),
    ) % params.detection_modulus
    hit = predicate_value == params.target
    return SampleResult(
        task_id=task.task_id,
        run_status=run_status,
        outcome_status=outcome_status,
        hit=hit,
        selected_index=selected_index,
        encoded_code=encoded_code,
        key_components=components,
        predicate_value=predicate_value,
        reason="predicate matched" if hit else "predicate did not match",
    )


def _status(value: Any, default: str) -> str:
    return value if isinstance(value, str) and value else default


def _optional_text(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None
