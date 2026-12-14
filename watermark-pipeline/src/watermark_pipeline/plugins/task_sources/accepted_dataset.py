"""Load the accepted watermark dataset and expose its saved problem SRO/patches."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ...core.contracts import PluginDescriptor, TaskRecord


_TASK_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_SRO_FIELDS = ("subject", "relation", "object")


class AcceptedDatasetTaskSource:
    """Import accepted records without re-extracting their SRO or rerunning a model."""

    descriptor = PluginDescriptor(
        category="task_source",
        plugin_id="accepted-dataset",
        api_version="1.0",
        task_types=("software_issue",),
        input_kinds=("accepted_dataset_json", "derived_trajectory"),
        output_kinds=("task_record", "patch_artifact"),
    )

    def load(self, config: Mapping[str, Any]) -> list[TaskRecord]:
        accepted_path = _required_path(config, "accepted_path")
        run_dir = _required_path(config, "run_dir")
        patch_output_dir = _required_path(config, "patch_output_dir")
        if not accepted_path.is_file():
            raise ValueError(f"accepted dataset file not found: {accepted_path}")
        if not run_dir.is_dir():
            raise ValueError(f"accepted dataset run_dir is not a directory: {run_dir}")

        try:
            accepted = json.loads(accepted_path.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(f"cannot read accepted dataset {accepted_path}: {error}") from error
        if not isinstance(accepted, list) or any(not isinstance(row, Mapping) for row in accepted):
            raise ValueError("accepted dataset must be a JSON array of objects")

        excluded_ids = _read_training_exclusions(config.get("training_report"))
        limit = config.get("limit")
        if limit is not None and (
            isinstance(limit, bool) or not isinstance(limit, int) or limit < 1
        ):
            raise ValueError("accepted dataset 'limit' must be a positive integer")

        patch_output_dir.mkdir(parents=True, exist_ok=True)
        tasks: list[TaskRecord] = []
        seen_ids: set[str] = set()
        for record_number, row in enumerate(accepted, start=1):
            task_id = row.get("instance_id")
            if not isinstance(task_id, str) or not _TASK_ID.fullmatch(task_id):
                raise ValueError(
                    f"accepted dataset record {record_number} has an invalid instance_id"
                )
            if task_id in seen_ids:
                raise ValueError(f"accepted dataset contains duplicate instance_id {task_id!r}")
            seen_ids.add(task_id)

            task_sro = row.get("task_sro")
            if not isinstance(task_sro, Mapping):
                raise ValueError(f"accepted dataset task {task_id!r} has no task_sro object")
            sro = {field: task_sro.get(field) for field in _SRO_FIELDS}
            if any(value is None for value in sro.values()):
                raise ValueError(
                    f"accepted dataset task {task_id!r} has an incomplete task_sro"
                )
            problem_key = json.dumps(
                sro,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )

            trajectory_value = row.get("derived_trajectory")
            if not isinstance(trajectory_value, str) or not trajectory_value.strip():
                raise ValueError(
                    f"accepted dataset task {task_id!r} has no derived_trajectory path"
                )
            trajectory_path = (run_dir / trajectory_value).resolve()
            try:
                trajectory_path.relative_to(run_dir)
            except ValueError as error:
                raise ValueError(
                    f"derived trajectory escapes dataset run_dir: {trajectory_value}"
                ) from error
            if not trajectory_path.is_file():
                raise ValueError(
                    f"derived trajectory for task {task_id!r} not found: {trajectory_path}"
                )

            try:
                trajectory = json.loads(trajectory_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as error:
                raise ValueError(
                    f"cannot read derived trajectory for task {task_id!r}: {error}"
                ) from error
            info = trajectory.get("info") if isinstance(trajectory, Mapping) else None
            patch = info.get("submission") if isinstance(info, Mapping) else None
            artifact_refs: dict[str, str] = {}
            run_status = "dataset_imported"
            run_error = None
            if isinstance(patch, str) and patch.strip():
                patch_path = patch_output_dir / f"{task_id}.patch"
                _write_text_atomic(patch_path, patch)
                artifact_refs["patch"] = str(patch_path.resolve())
            else:
                run_status = "missing_submission"
                run_error = "derived trajectory has no non-empty info.submission"

            training_included = task_id not in excluded_ids
            task = TaskRecord(
                task_id=task_id,
                task_type="software_issue",
                payload=dict(row),
                problem_key=problem_key,
                metadata={
                    "source_path": str(accepted_path),
                    "source_record_number": record_number,
                    "derived_trajectory": str(trajectory_path),
                    "artifact_refs": artifact_refs,
                    "run_status": run_status,
                    "run_error": run_error,
                    "training_included": training_included,
                },
            )
            tasks.append(task)
            if limit is not None and len(tasks) >= limit:
                break

        if not tasks:
            raise ValueError("accepted dataset did not contain any task records")
        return tasks


def _required_path(config: Mapping[str, Any], name: str) -> Path:
    value = config.get(name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"accepted dataset source requires a non-empty '{name}'")
    return Path(value).expanduser().resolve()


def _read_training_exclusions(value: Any) -> set[str]:
    if value is None or value == "":
        return set()
    if not isinstance(value, str) or not value.strip():
        raise ValueError("accepted dataset 'training_report' must be a path when set")
    path = Path(value).expanduser().resolve()
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read training report {path}: {error}") from error
    exclusions = report.get("exclusions") if isinstance(report, Mapping) else None
    if not isinstance(exclusions, list):
        raise ValueError(f"training report has no exclusions list: {path}")
    ids: set[str] = set()
    for item in exclusions:
        if not isinstance(item, Mapping):
            raise ValueError(f"training report contains an invalid exclusion: {path}")
        task_id = item.get("instance_id")
        if not isinstance(task_id, str) or not task_id:
            raise ValueError(f"training report exclusion has no instance_id: {path}")
        ids.add(task_id)
    return ids


def _write_text_atomic(path: Path, value: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(value, encoding="utf-8")
    temporary.replace(path)


def create(config: Mapping[str, Any]) -> AcceptedDatasetTaskSource:
    del config
    return AcceptedDatasetTaskSource()
