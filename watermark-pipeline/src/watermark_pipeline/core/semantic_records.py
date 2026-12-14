"""Read and update JSON/JSONL rows for semantic response watermarking."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


def load_records(path: Path, input_format: str = "auto") -> list[dict[str, Any]]:
    if not path.is_file():
        raise ValueError(f"input file does not exist: {path}")
    selected_format = input_format
    if selected_format == "auto":
        selected_format = "jsonl" if path.suffix.casefold() in {".jsonl", ".ndjson"} else "json"
    if selected_format == "jsonl":
        records: list[dict[str, Any]] = []
        for line_number, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"invalid JSON at {path}:{line_number}: {error.msg}"
                ) from error
            records.append(_mapping_record(value, f"{path}:{line_number}"))
        return records
    if selected_format != "json":
        raise ValueError("input_format must be 'auto', 'json', or 'jsonl'")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid JSON in {path}: {error.msg}") from error
    if isinstance(value, list):
        return [_mapping_record(item, f"{path}[{index}]") for index, item in enumerate(value)]
    if isinstance(value, Mapping):
        for key in ("records", "tasks", "data", "instances"):
            nested = value.get(key)
            if isinstance(nested, list):
                return [
                    _mapping_record(item, f"{path}.{key}[{index}]")
                    for index, item in enumerate(nested)
                ]
        return [dict(value)]
    raise ValueError("JSON input must be an object, an array, or contain a records array")


def write_jsonl_new(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    content = "".join(
        json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n"
        for record in records
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8") as stream:
            stream.write(content)
    except FileExistsError as error:
        raise ValueError(f"output file already exists: {path}") from error


def get_field(record: Mapping[str, Any], field_path: str) -> Any:
    value: Any = record
    for part in field_path.split("."):
        if not isinstance(value, Mapping) or part not in value:
            return None
        value = value[part]
    return value


def set_field(record: dict[str, Any], field_path: str, value: Any) -> None:
    parts = field_path.split(".")
    parent = record
    for part in parts[:-1]:
        existing = parent.get(part)
        if existing is None:
            existing = {}
            parent[part] = existing
        if not isinstance(existing, dict):
            raise ValueError(
                f"cannot set {field_path!r}: intermediate field {part!r} is not an object"
            )
        parent = existing
    parent[parts[-1]] = value


def extract_query_response(
    record: Mapping[str, Any],
    *,
    query_field: str,
    response_field: str,
    trajectory_path_field: str | None = None,
    base_dir: Path | None = None,
) -> tuple[str, str, str]:
    query = get_field(record, query_field)
    if not isinstance(query, str) or not query.strip():
        raise ValueError(f"field {query_field!r} must contain non-empty query text")

    response = get_field(record, response_field)
    if isinstance(response, str) and response.strip():
        return query, response, "record_field"

    if trajectory_path_field:
        trajectory_ref = get_field(record, trajectory_path_field)
        if isinstance(trajectory_ref, str) and trajectory_ref.strip():
            trajectory_path = Path(trajectory_ref).expanduser()
            if not trajectory_path.is_absolute() and base_dir is not None:
                trajectory_path = base_dir / trajectory_path
            response = _last_trajectory_response(trajectory_path.resolve())
            return query, response, "trajectory"

    raise ValueError(
        f"response text is unavailable in {response_field!r}; "
        "provide response text or a trajectory_path_field"
    )


def _last_trajectory_response(path: Path) -> str:
    if not path.is_file():
        raise ValueError(f"trajectory file does not exist: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read trajectory {path}: {error}") from error
    trajectory = payload.get("trajectory") if isinstance(payload, Mapping) else None
    if not isinstance(trajectory, list) or not trajectory:
        raise ValueError(f"trajectory {path} has no non-empty trajectory list")
    response = trajectory[-1].get("response") if isinstance(trajectory[-1], Mapping) else None
    if not isinstance(response, str) or not response.strip():
        raise ValueError(f"trajectory {path} has no final response text")
    return response


def _mapping_record(value: Any, source: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"record at {source} must be an object")
    return dict(value)
