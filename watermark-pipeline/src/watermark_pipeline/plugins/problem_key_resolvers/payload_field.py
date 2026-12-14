"""Resolve a stable problem key from a task payload field."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ...core.contracts import PluginDescriptor, TaskRecord


_MISSING = object()


class PayloadFieldProblemKeyResolver:
    descriptor = PluginDescriptor(
        category="problem_key",
        plugin_id="provided-field",
        api_version="1.0",
        input_kinds=("task_record",),
        output_kinds=("problem_key",),
    )

    def resolve(self, task: TaskRecord, config: Mapping[str, Any]) -> str:
        field = config.get("field", "problem_key")
        if not isinstance(field, str) or not field.strip():
            raise ValueError("problem key resolver 'field' must be non-empty text")

        value = _lookup(task.payload, field.strip())
        if value is _MISSING or value is None or value == "":
            value = task.problem_key
        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"task {task.task_id!r} has no non-empty problem key in {field!r}"
            )
        return value.strip()


def _lookup(value: Any, field_path: str) -> Any:
    current = value
    for part in field_path.split("."):
        if not isinstance(current, Mapping) or part not in current:
            return _MISSING
        current = current[part]
    return current


def create(config: Mapping[str, Any]) -> PayloadFieldProblemKeyResolver:
    del config
    return PayloadFieldProblemKeyResolver()
