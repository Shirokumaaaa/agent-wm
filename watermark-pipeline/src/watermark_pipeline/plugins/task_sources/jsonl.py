"""Import generic task bundles from JSON arrays/objects or JSONL files."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Iterator

from ...core.contracts import PluginDescriptor, TaskRecord


_ENVELOPE_FIELDS = ("instances", "tasks", "records", "data")
_MISSING = object()


class JsonTaskSource:
    """Load task records while preserving each source record as the payload."""

    descriptor = PluginDescriptor(
        category="task_source",
        plugin_id="json",
        api_version="1.0",
        input_kinds=("json", "jsonl"),
        output_kinds=("task_record",),
    )

    def load(self, config: Mapping[str, Any]) -> list[TaskRecord]:
        paths = _configured_paths(config)
        input_format = _text_option(config, "format", "auto").lower()
        if input_format not in {"auto", "json", "jsonl"}:
            raise ValueError("task source 'format' must be 'auto', 'json' or 'jsonl'")

        id_field = _text_option(config, "id_field", "task_id")
        task_type = _text_option(config, "task_type", "software_issue")
        task_type_field = _optional_text_option(config, "task_type_field")
        problem_key_field = _optional_text_option(
            config, "problem_key_field", default="problem_key"
        )
        records_field = _optional_text_option(config, "records_field")

        tasks: list[TaskRecord] = []
        seen_ids: dict[str, tuple[Path, int]] = {}
        for path in paths:
            resolved_path = path.expanduser().resolve()
            if not resolved_path.is_file():
                raise ValueError(f"task source path is not a file: {resolved_path}")
            file_format = _format_for_path(resolved_path, input_format)
            for record_number, record in _read_records(
                resolved_path,
                file_format=file_format,
                records_field=records_field,
            ):
                if not isinstance(record, Mapping):
                    raise ValueError(
                        f"task record {record_number} in {resolved_path} must be a JSON object"
                    )
                payload = dict(record)

                task_id_value = _lookup(payload, id_field)
                if not isinstance(task_id_value, str) or not task_id_value.strip():
                    raise ValueError(
                        f"task record {record_number} in {resolved_path} needs a non-empty "
                        f"string field {id_field!r}"
                    )
                task_id = task_id_value.strip()
                if task_id in seen_ids:
                    previous_path, previous_number = seen_ids[task_id]
                    raise ValueError(
                        f"duplicate task ID {task_id!r} at {resolved_path}:{record_number}; "
                        f"first seen at {previous_path}:{previous_number}"
                    )
                seen_ids[task_id] = (resolved_path, record_number)

                record_task_type = task_type
                if task_type_field is not None:
                    value = _lookup(payload, task_type_field)
                    if not isinstance(value, str) or not value.strip():
                        raise ValueError(
                            f"task {task_id!r} needs a non-empty string field "
                            f"{task_type_field!r}"
                        )
                    record_task_type = value.strip()

                problem_key: str | None = None
                if problem_key_field is not None:
                    value = _lookup(payload, problem_key_field)
                    if value is not _MISSING and value is not None:
                        if not isinstance(value, str) or not value.strip():
                            raise ValueError(
                                f"task {task_id!r} field {problem_key_field!r} "
                                "must be a non-empty string when present"
                            )
                        problem_key = value.strip()

                tasks.append(
                    TaskRecord(
                        task_id=task_id,
                        task_type=record_task_type,
                        payload=payload,
                        problem_key=problem_key,
                        metadata={
                            "source_path": str(resolved_path),
                            "source_record_number": record_number,
                            "source_format": file_format,
                        },
                    )
                )

        if not tasks:
            raise ValueError("task source did not contain any task records")
        return tasks


def _configured_paths(config: Mapping[str, Any]) -> list[Path]:
    path_value = config.get("path")
    paths_value = config.get("paths")
    if path_value is not None and paths_value is not None:
        raise ValueError("configure either task source 'path' or 'paths', not both")

    if path_value is not None:
        values: Sequence[Any] = [path_value]
    elif isinstance(paths_value, Sequence) and not isinstance(
        paths_value, (str, bytes, bytearray)
    ):
        values = paths_value
    else:
        raise ValueError("task source requires a 'path' or a non-empty 'paths' list")

    if not values:
        raise ValueError("task source 'paths' must not be empty")

    paths: list[Path] = []
    for value in values:
        if not isinstance(value, (str, Path)) or not str(value).strip():
            raise ValueError("task source paths must be non-empty strings")
        path = Path(value).expanduser()
        if path.is_dir():
            raise ValueError(
                f"task source path must point to a JSON/JSONL file, not a directory: {path}"
            )
        paths.append(path)
    return paths


def _text_option(config: Mapping[str, Any], name: str, default: str) -> str:
    value = config.get(name, default)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"task source {name!r} must be a non-empty string")
    return value.strip()


def _optional_text_option(
    config: Mapping[str, Any], name: str, default: str | None = None
) -> str | None:
    value = config.get(name, default)
    if value is None or value == "":
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"task source {name!r} must be a non-empty string when set")
    return value.strip()


def _format_for_path(path: Path, requested: str) -> str:
    if requested != "auto":
        return requested
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        return "jsonl"
    if suffix == ".json":
        return "json"
    raise ValueError(
        f"cannot infer task source format from {path}; use a .json/.jsonl file "
        "or set 'format' explicitly"
    )


def _read_records(
    path: Path, *, file_format: str, records_field: str | None
) -> Iterator[tuple[int, Any]]:
    try:
        content = path.read_text(encoding="utf-8-sig")
    except OSError as error:
        raise ValueError(f"cannot read task source {path}: {error}") from error

    if file_format == "jsonl":
        found_record = False
        for line_number, line in enumerate(content.splitlines(), start=1):
            if not line.strip():
                continue
            found_record = True
            try:
                yield line_number, json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"invalid JSON in {path}:{line_number}: {error.msg}"
                ) from error
        if not found_record:
            raise ValueError(f"task source JSONL file is empty: {path}")
        return

    try:
        document = json.loads(content)
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid JSON in {path}: {error.msg}") from error

    if records_field is not None:
        document = _lookup(document, records_field)
        if document is _MISSING:
            raise ValueError(
                f"task source {path} has no configured records field {records_field!r}"
            )
    elif isinstance(document, Mapping):
        envelopes = [
            key
            for key in _ENVELOPE_FIELDS
            if isinstance(document.get(key), list)
        ]
        if len(envelopes) > 1:
            raise ValueError(
                f"task source {path} has multiple record lists {envelopes}; "
                "configure 'records_field'"
            )
        if envelopes:
            document = document[envelopes[0]]

    if isinstance(document, list):
        if not document:
            raise ValueError(f"task source JSON array is empty: {path}")
        yield from enumerate(document, start=1)
    else:
        yield 1, document


def _lookup(value: Any, field_path: str) -> Any:
    current = value
    for part in field_path.split("."):
        if not isinstance(current, Mapping) or part not in current:
            return _MISSING
        current = current[part]
    return current


def create(config: Mapping[str, Any]) -> JsonTaskSource:
    """Plugin factory; loader options are passed to ``load`` by the pipeline."""
    del config
    return JsonTaskSource()
