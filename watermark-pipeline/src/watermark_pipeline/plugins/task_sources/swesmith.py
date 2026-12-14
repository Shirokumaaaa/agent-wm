"""SWE-smith/SWE-bench-style task artifact adapter; no external imports."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ...core.contracts import PluginDescriptor, TaskRecord
from .jsonl import JsonTaskSource, _lookup


class SWEsmithTaskSource(JsonTaskSource):
    """Import exported SWE-smith task instances from JSON or JSONL."""

    descriptor = PluginDescriptor(
        category="task_source",
        plugin_id="swesmith",
        api_version="1.0",
        task_types=("software_issue",),
        input_kinds=("swesmith_json", "swesmith_jsonl"),
        output_kinds=("task_record",),
    )

    def load(self, config: Mapping[str, Any]) -> list[TaskRecord]:
        options = dict(config)
        options.setdefault("id_field", "instance_id")
        configured_task_type = options.get("task_type", "software_issue")
        if (
            configured_task_type != "software_issue"
            or options.get("task_type_field") is not None
        ):
            raise ValueError("SWE-smith task source only emits 'software_issue' tasks")
        options["task_type"] = "software_issue"
        options.setdefault("problem_key_field", "problem_key")
        tasks = super().load(options)

        require_statement = options.get("require_problem_statement", True)
        if not isinstance(require_statement, bool):
            raise ValueError("task source 'require_problem_statement' must be a boolean")
        statement_field = options.get("problem_statement_field", "problem_statement")
        if not isinstance(statement_field, str) or not statement_field.strip():
            raise ValueError(
                "task source 'problem_statement_field' must be a non-empty string"
            )
        if require_statement:
            for task in tasks:
                statement = _lookup(task.payload, statement_field.strip())
                if not isinstance(statement, str) or not statement.strip():
                    source_path = task.metadata.get("source_path", "<unknown>")
                    source_number = task.metadata.get("source_record_number", "?")
                    raise ValueError(
                        f"SWE-smith task {task.task_id!r} in {source_path} record "
                        f"{source_number} has no non-empty {statement_field!r}; "
                        "provide issue-enriched task instances or set "
                        "require_problem_statement = false for import-only use"
                    )
        return tasks


def create(config: Mapping[str, Any]) -> SWEsmithTaskSource:
    """Plugin factory; loader options are passed to ``load`` by the pipeline."""
    del config
    return SWEsmithTaskSource()
