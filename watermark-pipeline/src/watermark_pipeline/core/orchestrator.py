"""Compose plugins into online-run and offline-detection workflows."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import validate_config
from .contracts import (
    DetectionParameters,
    EnvironmentHandle,
    KeyMaterial,
    ModelBinding,
    PluginDescriptor,
    RunArtifact,
    RunRequest,
    SampleResult,
    TaskRecord,
)
from .detection.bit_selection import select_bit
from .detection.aggregate import summarize
from .detection.hashing import resolve_key
from .detection.predicate import evaluate
from .execution import execute_batch
from .registry import PluginRegistry
from .reporting.report import write_report


_SAFE_PATH_PART = re.compile(r"[^A-Za-z0-9._-]+")
_API_VERSION = "1.0"
_RUN_RECORDS_NAME = "run_artifacts.jsonl"


class Pipeline:
    def __init__(self, registry: PluginRegistry | None = None) -> None:
        self.registry = registry or PluginRegistry()

    def run(self, config: dict[str, object]) -> Path:
        """Execute all configured tasks, persist native artifacts, detect, report."""
        validate_config(config, mode="run")
        plugin_configs = _plugin_configs(config)
        source_config = _plugin_config(plugin_configs, "task_source")
        model_config = _plugin_config(plugin_configs, "model_backend")
        harness_config = _plugin_config(plugin_configs, "harness")
        environment_config = _plugin_config(plugin_configs, "environment")
        builder_config = _plugin_config(plugin_configs, "key_builder")

        task_source = self._create_plugin("task_source", source_config)
        tasks = list(task_source.load(source_config))
        _validate_tasks(tasks)

        problem_resolver, resolved_tasks = self._resolve_problem_keys(
            tasks, plugin_configs
        )
        params = _detection_parameters(config)
        _preflight_detection(params, resolved_tasks)

        model_backend = self._create_plugin("model_backend", model_config)
        model = model_backend.prepare(model_config)
        if not isinstance(model, ModelBinding):
            raise TypeError("model backend must return a ModelBinding")
        harness = self._create_plugin("harness", harness_config)
        environment = self._create_plugin("environment", environment_config)
        key_builder = self._create_plugin("key_builder", builder_config)
        execution_environment_config = dict(environment_config)
        task_fields = harness_config.get("task_fields", {})
        if "image_field" not in execution_environment_config and isinstance(
            task_fields, Mapping
        ):
            configured_image_field = task_fields.get("image_name")
            if isinstance(configured_image_field, str) and configured_image_field:
                execution_environment_config["image_field"] = configured_image_field
        for plugin in (task_source, harness, environment, key_builder, problem_resolver):
            if plugin is not None:
                _validate_plugin_task_types(plugin, resolved_tasks)

        output_dir = _run_output_dir(config)
        if output_dir.exists() and any(output_dir.iterdir()):
            raise ValueError(
                f"run output directory is not empty: {output_dir}; choose a fresh output_name"
            )
        output_dir.mkdir(parents=True, exist_ok=True)

        run_artifacts = self._execute_tasks(
            resolved_tasks,
            model=model,
            harness=harness,
            harness_config=harness_config,
            environment=environment,
            environment_config=execution_environment_config,
            output_dir=output_dir,
        )
        _write_run_records(output_dir / _RUN_RECORDS_NAME, resolved_tasks, run_artifacts)

        results = _detect_results(
            resolved_tasks,
            run_artifacts,
            key_builder,
            builder_config,
            params,
        )
        manifest = _manifest(
            workflow="run",
            output_dir=output_dir,
            tasks=resolved_tasks,
            params=params,
            plugin_descriptors={
                "task_source": task_source,
                "model_backend": model_backend,
                "harness": harness,
                "environment": environment,
                "problem_key": problem_resolver,
                "key_builder": key_builder,
            },
            model_name=model.options.get("name"),
        )
        _write_detection_report(results, params, output_dir, manifest)
        return output_dir

    def detect_existing(self, config: dict[str, object]) -> Path:
        """Detect from persisted run artifacts or a task-source artifact bundle."""
        validate_config(config, mode="detect")
        plugin_configs = _plugin_configs(config)
        builder_config = _plugin_config(plugin_configs, "key_builder")
        key_builder = self._create_plugin("key_builder", builder_config)
        params = _detection_parameters(config)

        detect_config = config["detect"]
        assert isinstance(detect_config, Mapping)
        input_mode = detect_config.get("input_mode", "run_artifacts")
        source_run_dir: Path | None = None
        task_source = None
        if input_mode == "task_source":
            source_config = _plugin_config(plugin_configs, "task_source")
            task_source = self._create_plugin("task_source", source_config)
            tasks = list(task_source.load(source_config))
            _validate_tasks(tasks)
            problem_resolver, tasks = self._resolve_problem_keys(tasks, plugin_configs)
            _validate_plugin_task_types(task_source, tasks)
            run_artifacts = _artifacts_from_task_metadata(tasks)
        else:
            problem_resolver, _ = self._resolve_problem_keys([], plugin_configs)
            source_run_dir = Path(str(detect_config["run_dir"])).expanduser().resolve()
            if not source_run_dir.is_dir():
                raise ValueError(
                    f"[detect].run_dir is not a directory: {source_run_dir}"
                )
            tasks, run_artifacts = _read_run_records(
                source_run_dir / _RUN_RECORDS_NAME, source_run_dir
            )
            tasks = _resolve_tasks_from_existing(tasks, problem_resolver, plugin_configs)
        _preflight_detection(params, tasks)

        output_value = detect_config.get("output_dir")
        output_dir = (
            Path(str(output_value)).expanduser().resolve()
            if isinstance(output_value, str) and output_value.strip()
            else source_run_dir / "detection"
        )
        if output_dir.exists() and any(output_dir.iterdir()):
            raise ValueError(
                f"detection output directory is not empty: {output_dir}; choose a fresh output_dir"
            )
        output_dir.mkdir(parents=True, exist_ok=True)

        results = _detect_results(
            tasks,
            run_artifacts,
            key_builder,
            builder_config,
            params,
        )
        manifest = _manifest(
            workflow="detect",
            output_dir=output_dir,
            tasks=tasks,
            params=params,
            plugin_descriptors={
                "task_source": task_source,
                "problem_key": problem_resolver,
                "key_builder": key_builder,
            },
            source_run_dir=source_run_dir,
        )
        _write_detection_report(results, params, output_dir, manifest)
        return output_dir

    def _create_plugin(self, category: str, config: Mapping[str, Any]) -> Any:
        plugin_id = config.get("id")
        if not isinstance(plugin_id, str):
            raise ValueError(f"[plugins.{category}] requires a plugin id")
        plugin = self.registry.create(category, plugin_id, config)
        descriptor = getattr(plugin, "descriptor", None)
        if not isinstance(descriptor, PluginDescriptor):
            raise TypeError(
                f"{category} plugin {plugin_id!r} must provide a PluginDescriptor"
            )
        if descriptor.category != category or descriptor.plugin_id != plugin_id:
            raise ValueError(
                f"configured plugin {category}:{plugin_id} does not match its descriptor "
                f"({descriptor.category}:{descriptor.plugin_id})"
            )
        if descriptor.api_version != _API_VERSION:
            raise ValueError(
                f"plugin {category}:{plugin_id} uses API {descriptor.api_version!r}; "
                f"this pipeline requires {_API_VERSION!r}"
            )
        required_methods = {
            "task_source": ("load",),
            "model_backend": ("prepare",),
            "harness": ("execute",),
            "environment": ("prepare", "cleanup"),
            "problem_key": ("resolve",),
            "key_builder": ("build",),
        }.get(category, ())
        missing_methods = [name for name in required_methods if not callable(getattr(plugin, name, None))]
        if missing_methods:
            raise TypeError(
                f"plugin {category}:{plugin_id} is missing required methods: {missing_methods}"
            )
        return plugin

    def _resolve_problem_keys(
        self,
        tasks: Sequence[TaskRecord],
        plugin_configs: Mapping[str, Any],
    ) -> tuple[Any | None, list[TaskRecord]]:
        resolver_config = plugin_configs.get("problem_key")
        resolver = None
        if resolver_config is not None:
            if not isinstance(resolver_config, Mapping):
                raise ValueError("[plugins.problem_key] must be a table")
            resolver = self._create_plugin("problem_key", resolver_config)

        resolved: list[TaskRecord] = []
        for task in tasks:
            if resolver is not None:
                key = resolver.resolve(task, resolver_config)
            else:
                key = task.problem_key
            if not isinstance(key, str) or not key.strip():
                raise ValueError(
                    f"task {task.task_id!r} has no problem_key; add one to the task "
                    "or configure [plugins.problem_key]"
                )
            resolved.append(replace(task, problem_key=key.strip()))
        return resolver, resolved

    def _execute_tasks(
        self,
        tasks: Sequence[TaskRecord],
        *,
        model: Any,
        harness: Any,
        harness_config: Mapping[str, Any],
        environment: Any,
        environment_config: Mapping[str, Any],
        output_dir: Path,
    ) -> list[RunArtifact]:
        grouped: list[tuple[EnvironmentHandle, list[TaskRecord]]] = []
        artifacts_by_id: dict[str, RunArtifact] = {}

        for task in tasks:
            try:
                handle = environment.prepare(task, environment_config, output_dir)
                if not isinstance(handle, EnvironmentHandle):
                    raise TypeError("environment plugin must return an EnvironmentHandle")
                group = next((item for item in grouped if item[0] == handle), None)
                if group is None:
                    grouped.append((handle, [task]))
                else:
                    group[1].append(task)
            except Exception as error:
                artifacts_by_id[task.task_id] = RunArtifact(
                    task_id=task.task_id,
                    status="environment_error",
                    error=str(error),
                )

        harness_options = harness_config.get("harness_options", {})
        if not isinstance(harness_options, Mapping):
            raise ValueError("[plugins.harness].harness_options must be a table")

        for handle, group_tasks in grouped:
            requests = [
                RunRequest(
                    task=task,
                    model=model,
                    environment=handle,
                    harness_options=harness_options,
                    output_dir=output_dir,
                )
                for task in group_tasks
            ]
            try:
                group_artifacts = execute_batch(harness, requests)
                _validate_run_artifacts(group_tasks, group_artifacts)
                artifacts_by_id.update(
                    (artifact.task_id, artifact) for artifact in group_artifacts
                )
            except Exception as error:
                message = f"harness execution failed: {error}"
                for task in group_tasks:
                    artifacts_by_id[task.task_id] = RunArtifact(
                        task_id=task.task_id,
                        status="harness_error",
                        metadata={"harness": _plugin_id(harness)},
                        error=message,
                    )
            finally:
                try:
                    environment.cleanup(handle)
                except Exception as error:
                    for task in group_tasks:
                        artifact = artifacts_by_id.get(task.task_id)
                        if artifact is not None:
                            metadata = dict(artifact.metadata)
                            metadata["environment_cleanup_error"] = str(error)
                            artifacts_by_id[task.task_id] = replace(
                                artifact, metadata=metadata
                            )

        return [artifacts_by_id[task.task_id] for task in tasks]


def _plugin_configs(config: Mapping[str, Any]) -> Mapping[str, Any]:
    plugins = config.get("plugins")
    if not isinstance(plugins, Mapping):
        raise ValueError("configuration must contain a [plugins] table")
    return plugins


def _plugin_config(
    plugins: Mapping[str, Any], category: str
) -> Mapping[str, Any]:
    value = plugins.get(category)
    if not isinstance(value, Mapping):
        raise ValueError(f"configuration must contain a [plugins.{category}] table")
    return value


def _validate_tasks(tasks: Sequence[TaskRecord]) -> None:
    if not tasks:
        raise ValueError("task source returned no task records")
    seen: set[str] = set()
    for task in tasks:
        if not isinstance(task, TaskRecord):
            raise TypeError("task source must return TaskRecord objects")
        if not isinstance(task.task_id, str) or not task.task_id.strip() or task.task_id in seen:
            raise ValueError(f"task source returned a missing or duplicate ID: {task.task_id!r}")
        if not isinstance(task.task_type, str) or not task.task_type.strip():
            raise ValueError(f"task {task.task_id!r} has no task_type")
        if not isinstance(task.payload, Mapping):
            raise TypeError(f"task {task.task_id!r} payload must be a mapping")
        seen.add(task.task_id)


def _validate_plugin_task_types(
    plugin: Any,
    tasks: Sequence[TaskRecord],
) -> None:
    descriptor = plugin.descriptor
    if descriptor.task_types:
        unsupported = sorted(
            {task.task_type for task in tasks if task.task_type not in descriptor.task_types}
        )
        if unsupported:
            raise ValueError(
                f"plugin {descriptor.category}:{descriptor.plugin_id} does not support "
                f"task types {unsupported}; supported types are {descriptor.task_types}"
            )


def _detection_parameters(config: Mapping[str, Any]) -> DetectionParameters:
    detector = config["detector"]
    assert isinstance(detector, Mapping)
    watermark_env = str(detector["watermark_env"])
    watermark = os.environ.get(watermark_env)
    if not watermark:
        raise ValueError(f"watermark environment variable {watermark_env!r} is unset or empty")
    return DetectionParameters(
        watermark_message=watermark,
        key_refs={
            "K": str(detector["key_1_env"]),
            "K1": str(detector["key_2_env"]),
            "K2": str(detector["key_3_env"]),
        },
        code_modulus=int(detector["code_modulus"]),
        detection_modulus=int(detector["detection_modulus"]),
        target=int(detector.get("target", 0)),
        algorithm_version=str(detector.get("algorithm_version", "head-patch-v1")),
    )


def _preflight_detection(
    params: DetectionParameters,
    tasks: Sequence[TaskRecord],
) -> None:
    for role in ("K", "K1", "K2"):
        resolve_key(params, role)
    for task in tasks:
        if not task.problem_key or not task.problem_key.strip():
            raise ValueError(f"task {task.task_id!r} has no resolved problem_key")
        select_bit(task.problem_key, params)


def _run_output_dir(config: Mapping[str, Any]) -> Path:
    run = config["run"]
    assert isinstance(run, Mapping)
    output_root = Path(str(run["output_root"])).expanduser().resolve()
    template = str(run["output_name"])
    plugins = _plugin_configs(config)
    harness = _plugin_config(plugins, "harness")
    model_backend = _plugin_config(plugins, "model_backend")
    model_name = model_backend.get("name", model_backend.get("id", "model"))
    values = {
        "date": datetime.now(timezone.utc).strftime("%Y%m%d"),
        "harness_name": _plugin_id_from_config(harness),
        "model_name": str(model_name),
    }
    safe_values = {key: _safe_path_part(value) for key, value in values.items()}
    try:
        name = template.format_map(safe_values)
    except (KeyError, ValueError) as error:
        raise ValueError(f"[run].output_name template is invalid: {error}") from error
    if not name or Path(name).name != name or name in {".", ".."}:
        raise ValueError("[run].output_name must render to one safe directory name")
    return output_root / name


def _safe_path_part(value: Any) -> str:
    normalized = _SAFE_PATH_PART.sub("-", str(value)).strip(".-_")
    return normalized or "unnamed"


def _plugin_id_from_config(config: Mapping[str, Any]) -> str:
    return str(config.get("id", "plugin"))


def _plugin_id(plugin: Any) -> str:
    descriptor = getattr(plugin, "descriptor", None)
    return descriptor.plugin_id if isinstance(descriptor, PluginDescriptor) else type(plugin).__name__


def _validate_run_artifacts(
    tasks: Sequence[TaskRecord], artifacts: Sequence[RunArtifact]
) -> None:
    expected = {task.task_id for task in tasks}
    found = [artifact.task_id for artifact in artifacts]
    if len(found) != len(set(found)) or set(found) != expected:
        raise ValueError(
            "harness must return exactly one RunArtifact for every requested task; "
            f"expected={sorted(expected)}, received={found}"
        )


def _write_run_records(
    path: Path,
    tasks: Sequence[TaskRecord],
    artifacts: Sequence[RunArtifact],
) -> None:
    artifact_by_id = {artifact.task_id: artifact for artifact in artifacts}
    rows: list[dict[str, Any]] = []
    for task in tasks:
        artifact = artifact_by_id[task.task_id]
        refs = {
            name: _stored_artifact_ref(value, path.parent)
            for name, value in artifact.artifact_refs.items()
        }
        rows.append(
            {
                "task": asdict(task),
                "run_artifact": {
                    "task_id": artifact.task_id,
                    "status": artifact.status,
                    "artifact_refs": refs,
                    "metadata": dict(artifact.metadata),
                    "error": artifact.error,
                },
            }
        )
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def _artifacts_from_task_metadata(tasks: Sequence[TaskRecord]) -> list[RunArtifact]:
    artifacts: list[RunArtifact] = []
    for task in tasks:
        raw_refs = task.metadata.get("artifact_refs", {})
        if not isinstance(raw_refs, Mapping):
            raise ValueError(
                f"task source metadata for {task.task_id!r} has invalid artifact_refs"
            )
        refs: dict[str, str] = {}
        for name, value in raw_refs.items():
            if not isinstance(name, str) or not isinstance(value, str):
                raise ValueError(
                    f"task source metadata for {task.task_id!r} has invalid artifact refs"
                )
            refs[name] = str(Path(value).expanduser().resolve())
        status = task.metadata.get("run_status", "dataset_imported")
        error = task.metadata.get("run_error")
        if not isinstance(status, str) or (error is not None and not isinstance(error, str)):
            raise ValueError(
                f"task source metadata for {task.task_id!r} has invalid run status"
            )
        artifacts.append(
            RunArtifact(
                task_id=task.task_id,
                status=status,
                artifact_refs=refs,
                metadata={
                    key: value
                    for key, value in task.metadata.items()
                    if key not in {"artifact_refs", "run_status", "run_error"}
                },
                error=error,
            )
        )
    return artifacts


def _stored_artifact_ref(value: Any, run_dir: Path) -> str:
    if not isinstance(value, str):
        return str(value)
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = path.resolve()
    try:
        return str(path.resolve().relative_to(run_dir.resolve()))
    except ValueError:
        return str(path.resolve())


def _read_run_records(path: Path, run_dir: Path) -> tuple[list[TaskRecord], list[RunArtifact]]:
    if not path.is_file():
        raise ValueError(f"run artifact index not found: {path}")
    tasks: list[TaskRecord] = []
    artifacts: list[RunArtifact] = []
    seen: set[str] = set()
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise ValueError(f"cannot read run artifact index {path}: {error}") from error
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"invalid JSON at {path}:{line_number}: {error.msg}") from error
        if not isinstance(row, Mapping):
            raise ValueError(f"run record at {path}:{line_number} must be an object")
        task_data = row.get("task")
        artifact_data = row.get("run_artifact")
        if not isinstance(task_data, Mapping) or not isinstance(artifact_data, Mapping):
            raise ValueError(f"run record at {path}:{line_number} is missing task/artifact data")
        task_id = task_data.get("task_id")
        payload = task_data.get("payload")
        artifact_id = artifact_data.get("task_id")
        refs = artifact_data.get("artifact_refs", {})
        metadata = artifact_data.get("metadata", {})
        if (
            not isinstance(task_id, str)
            or not task_id
            or task_id in seen
            or artifact_id != task_id
            or not isinstance(payload, Mapping)
            or not isinstance(refs, Mapping)
            or not isinstance(metadata, Mapping)
        ):
            raise ValueError(f"run record at {path}:{line_number} has invalid task/artifact fields")
        problem_key = task_data.get("problem_key")
        if problem_key is not None and not isinstance(problem_key, str):
            raise ValueError(f"run record at {path}:{line_number} has an invalid problem_key")
        task_metadata = task_data.get("metadata", {})
        if not isinstance(task_metadata, Mapping):
            raise ValueError(f"run record at {path}:{line_number} has invalid task metadata")

        restored_refs: dict[str, str] = {}
        for name, value in refs.items():
            if not isinstance(name, str) or not isinstance(value, str):
                raise ValueError(f"run record at {path}:{line_number} has invalid artifact refs")
            reference = Path(value).expanduser()
            if not reference.is_absolute():
                reference = run_dir / reference
            restored_refs[name] = str(reference.resolve())

        status = artifact_data.get("status")
        error = artifact_data.get("error")
        if not isinstance(status, str) or (error is not None and not isinstance(error, str)):
            raise ValueError(f"run record at {path}:{line_number} has invalid status/error")
        tasks.append(
            TaskRecord(
                task_id=task_id,
                task_type=str(task_data.get("task_type", "unknown")),
                payload=dict(payload),
                problem_key=problem_key,
                metadata=dict(task_metadata),
            )
        )
        artifacts.append(
            RunArtifact(
                task_id=task_id,
                status=status,
                artifact_refs=restored_refs,
                metadata=dict(metadata),
                error=error,
            )
        )
        seen.add(task_id)
    if not tasks:
        raise ValueError(f"run artifact index contains no tasks: {path}")
    return tasks, artifacts


def _resolve_tasks_from_existing(
    tasks: Sequence[TaskRecord],
    resolver: Any | None,
    plugin_configs: Mapping[str, Any],
) -> list[TaskRecord]:
    if resolver is None:
        return list(tasks)
    resolver_config = _plugin_config(plugin_configs, "problem_key")
    resolved: list[TaskRecord] = []
    for task in tasks:
        key = resolver.resolve(task, resolver_config)
        if not isinstance(key, str) or not key.strip():
            raise ValueError(f"task {task.task_id!r} has no resolved problem_key")
        resolved.append(replace(task, problem_key=key.strip()))
    return resolved


def _detect_results(
    tasks: Sequence[TaskRecord],
    artifacts: Sequence[RunArtifact],
    key_builder: Any,
    builder_config: Mapping[str, Any],
    params: DetectionParameters,
) -> list[SampleResult]:
    artifact_by_id = {artifact.task_id: artifact for artifact in artifacts}
    results: list[SampleResult] = []
    for task in tasks:
        artifact = artifact_by_id[task.task_id]
        try:
            key = key_builder.build(task, artifact, task.problem_key, builder_config)
            if not isinstance(key, KeyMaterial):
                raise TypeError("key builder must return KeyMaterial")
        except Exception as error:
            key = KeyMaterial(
                builder_id=_plugin_id(key_builder),
                serialized=b"",
                components={
                    "problem_key": task.problem_key,
                    "run_status": artifact.status,
                    "outcome_status": "builder_error",
                    "reason": f"key builder failed: {error}",
                },
            )
        results.append(evaluate(task, key, params, problem_key=task.problem_key))
    return results


def _write_detection_report(
    results: Sequence[SampleResult],
    params: DetectionParameters,
    output_dir: Path,
    manifest: Mapping[str, Any],
) -> None:
    summary = summarize(results, params.detection_modulus)
    training_results = [
        result
        for result in results
        if result.key_components.get("training_included") is True
    ]
    if training_results:
        summary["training_included_subset"] = summarize(
            training_results, params.detection_modulus
        )
    write_report(
        {"summary": summary, "results": results, "manifest": dict(manifest)},
        output_dir,
    )


def _manifest(
    *,
    workflow: str,
    output_dir: Path,
    tasks: Sequence[TaskRecord],
    params: DetectionParameters,
    plugin_descriptors: Mapping[str, Any],
    model_name: Any = None,
    source_run_dir: Path | None = None,
) -> dict[str, Any]:
    plugins = {
        category: _plugin_id(plugin)
        for category, plugin in plugin_descriptors.items()
        if plugin is not None
    }
    detector = {
        "algorithm_version": params.algorithm_version,
        "watermark_length": len(params.watermark_message),
        "code_modulus": params.code_modulus,
        "detection_modulus": params.detection_modulus,
        "target": params.target,
        "key_environment_names": dict(params.key_refs),
    }
    manifest: dict[str, Any] = {
        "workflow": workflow,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "output_dir": str(output_dir),
        "task_count": len(tasks),
        "plugins": plugins,
        "detector": detector,
    }
    if model_name is not None:
        manifest["model_name"] = str(model_name)
    if source_run_dir is not None:
        manifest["source_run_dir"] = str(source_run_dir)
    return manifest
