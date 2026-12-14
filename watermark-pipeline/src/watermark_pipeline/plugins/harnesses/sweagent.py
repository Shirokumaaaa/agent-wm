"""Native SWE-agent ``run-batch`` adapter without importing SWE-agent code."""

from __future__ import annotations

import copy
import json
import re
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from ...core.contracts import (
    EnvironmentHandle,
    ModelBinding,
    PluginDescriptor,
    RunArtifact,
    RunRequest,
    TaskRecord,
)


_SAFE_INSTANCE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_SAFE_ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_DEFAULT_MODEL_FIELDS = {
    "name": "options.name",
    "api_base": "endpoint",
    "api_key": "credential_env",
}
_BATCH_OPTIONS = (
    "num_workers",
    "random_delay_multiplier",
    "progress_bar",
    "raise_exceptions",
    "redo_existing",
    "env_var_path",
)


class SWEAgentHarness:
    """Runs native SWE-agent over file-backed instances and validates its output."""

    descriptor = PluginDescriptor(
        category="harness",
        plugin_id="sweagent",
        api_version="1.0",
        task_types=("software_issue", "swe_task"),
        input_kinds=("task_record", "model_binding", "environment_handle"),
        output_kinds=("sweagent_trajectory", "patch"),
    )

    def __init__(self, config: Mapping[str, Any]) -> None:
        executable = config.get("executable")
        if not isinstance(executable, str) or not executable.strip():
            raise ValueError("SWE-agent harness requires a non-empty 'executable'")

        project_dir_value = config.get("project_dir")
        project_dir = Path(project_dir_value).expanduser() if project_dir_value else Path.cwd()
        self.project_dir = project_dir.resolve()
        if not self.project_dir.is_dir():
            raise ValueError(f"SWE-agent project_dir is not a directory: {self.project_dir}")

        executable_path = Path(executable).expanduser()
        if executable_path.is_absolute() or "/" in executable or "\\" in executable:
            if not executable_path.is_absolute():
                executable_path = self.project_dir / executable_path
            self.executable = str(executable_path.resolve())
        else:
            self.executable = executable

        config_value = config.get("config")
        if not isinstance(config_value, str) or not config_value.strip():
            raise ValueError("SWE-agent harness requires a native SWE-agent 'config' file")
        native_config = Path(config_value).expanduser()
        if not native_config.is_absolute():
            native_config = self.project_dir / native_config
        self.native_config_path = native_config.resolve()
        if not self.native_config_path.is_file():
            raise ValueError(f"SWE-agent config file not found: {self.native_config_path}")

        self.timeout_seconds = config.get("timeout_seconds")
        if self.timeout_seconds is not None:
            self.timeout_seconds = float(self.timeout_seconds)
            if self.timeout_seconds <= 0:
                raise ValueError("timeout_seconds must be positive")

        self.task_fields = self._validate_field_map(
            config.get("task_fields", {}),
            defaults={
                "problem_statement": "problem_statement",
                "image_name": "image_name",
                "repo_name": "repo_name",
                "base_commit": "base_commit",
                "extra_fields": "extra_fields",
            },
            label="task_fields",
        )
        self.model_fields = self._validate_field_map(
            config.get("model_fields", {}),
            defaults=_DEFAULT_MODEL_FIELDS,
            label="model_fields",
        )
        self.batch_options = {key: config[key] for key in _BATCH_OPTIONS if key in config}

    @staticmethod
    def _validate_field_map(
        raw: Any, *, defaults: Mapping[str, str], label: str
    ) -> dict[str, str]:
        if not isinstance(raw, Mapping):
            raise ValueError(f"{label} must be a mapping")
        result = dict(defaults)
        for target, source in raw.items():
            if not isinstance(target, str) or not re.fullmatch(
                r"[A-Za-z_][A-Za-z0-9_]*", target
            ):
                raise ValueError(f"{label} contains an invalid field name: {target!r}")
            if not isinstance(source, str) or not source:
                raise ValueError(f"{label}.{target} must name a source field")
            result[target] = source
        return result

    def execute(self, request: RunRequest) -> RunArtifact:
        """Execute one task through native run-batch (a batch of size one)."""
        return self.execute_batch([request])[0]

    def execute_batch(self, requests: Sequence[RunRequest]) -> list[RunArtifact]:
        """Run compatible requests together using SWE-agent's native batch CLI."""
        if not requests:
            return []
        self._validate_batch_compatibility(requests)
        task_ids = [request.task.task_id for request in requests]
        self._validate_instance_ids(task_ids)

        output_root = requests[0].output_dir.expanduser().resolve()
        output_root.mkdir(parents=True, exist_ok=True)
        work_dir = output_root / ".sweagent"
        work_dir.mkdir(parents=True, exist_ok=True)
        task_file = work_dir / "instances.json"
        runtime_config_path = work_dir / "run-batch.yaml"
        trajectory_root = output_root / "trajectories"
        allow_redo = bool(self.batch_options.get("redo_existing", False))
        if trajectory_root.exists() and any(trajectory_root.iterdir()) and not allow_redo:
            raise ValueError(
                f"SWE-agent trajectory output already exists: {trajectory_root}; "
                "use a fresh run directory or set redo_existing = true"
            )

        instances = [self._to_simple_instance(request) for request in requests]
        self._write_json(task_file, instances)
        self._write_runtime_config(
            runtime_config_path,
            task_file=task_file,
            output_dir=trajectory_root,
            request=requests[0],
        )
        trajectory_root.mkdir(parents=True, exist_ok=True)

        stdout_path = output_root / "sweagent.stdout.log"
        stderr_path = output_root / "sweagent.stderr.log"
        command = [
            self.executable,
            "run-batch",
            "--config",
            str(runtime_config_path),
        ]
        return_code: int | None = None
        process_error: str | None = None
        try:
            with stdout_path.open("w", encoding="utf-8") as stdout_file, stderr_path.open(
                "w", encoding="utf-8"
            ) as stderr_file:
                completed = subprocess.run(
                    command,
                    cwd=self.project_dir,
                    stdout=stdout_file,
                    stderr=stderr_file,
                    text=True,
                    timeout=self.timeout_seconds,
                    check=False,
                )
            return_code = completed.returncode
            if return_code != 0:
                process_error = f"SWE-agent run-batch exited with status {return_code}"
        except subprocess.TimeoutExpired:
            process_error = f"SWE-agent run-batch exceeded {self.timeout_seconds:g} seconds"
        except OSError as error:
            process_error = f"could not start SWE-agent: {error}"

        artifacts, batch_errors = validate_batch_outputs(
            expected_ids=task_ids,
            output_dir=trajectory_root,
            process_returncode=return_code,
            process_error=process_error,
            log_refs={"stdout": str(stdout_path), "stderr": str(stderr_path)},
        )
        report = {
            "status": "succeeded" if not batch_errors and all(a.error is None for a in artifacts) else "failed",
            "expected_instance_ids": task_ids,
            "instances_by_status": _group_statuses(artifacts),
            "errors": batch_errors,
            "artifacts": {artifact.task_id: dict(artifact.artifact_refs) for artifact in artifacts},
        }
        self._write_json(trajectory_root / "batch_validation.json", report)
        return artifacts

    def _validate_batch_compatibility(self, requests: Sequence[RunRequest]) -> None:
        first = requests[0]
        for request in requests[1:]:
            if request.output_dir.expanduser().resolve() != first.output_dir.expanduser().resolve():
                raise ValueError("native SWE-agent batch requests must share one output_dir")
            if request.model != first.model:
                raise ValueError("native SWE-agent batch requests must share one model binding")
            if request.environment != first.environment:
                raise ValueError("native SWE-agent batch requests must share one environment handle")
            if request.harness_options != first.harness_options:
                raise ValueError("native SWE-agent batch requests must share harness_options")

    @staticmethod
    def _validate_instance_ids(task_ids: Sequence[str]) -> None:
        invalid = [task_id for task_id in task_ids if not _SAFE_INSTANCE_ID.fullmatch(task_id)]
        if invalid:
            raise ValueError(
                "SWE-agent task IDs must be safe path components containing only letters, "
                f"digits, '.', '_' or '-': {invalid!r}"
            )
        seen: set[str] = set()
        duplicates: set[str] = set()
        for task_id in task_ids:
            if task_id in seen:
                duplicates.add(task_id)
            seen.add(task_id)
        if duplicates:
            raise ValueError(f"duplicate SWE-agent task IDs: {sorted(duplicates)}")

    def _payload_value(self, task: TaskRecord, native_field: str) -> Any:
        source_field = self.task_fields.get(native_field)
        if source_field is None:
            return None
        return task.payload.get(source_field)

    def _to_simple_instance(self, request: RunRequest) -> dict[str, Any]:
        task = request.task
        statement = self._payload_value(task, "problem_statement")
        if not isinstance(statement, str) or not statement.strip():
            raise ValueError(
                f"task {task.task_id!r} is missing a non-empty problem_statement; "
                "configure task_fields.problem_statement to map the source field"
            )

        base_config = self._load_native_config()
        source_instances = base_config.get("instances", {})
        deployment = (
            source_instances.get("deployment", {})
            if isinstance(source_instances, dict)
            else {}
        )
        deployment = copy.deepcopy(deployment) if isinstance(deployment, dict) else {}
        environment_deployment = request.environment.metadata.get("deployment")
        if environment_deployment is not None:
            if not isinstance(environment_deployment, Mapping):
                raise ValueError("environment.metadata.deployment must be a mapping")
            deployment.update(environment_deployment)

        image_name = self._payload_value(task, "image_name")
        if image_name is None or image_name == "":
            image_name = request.environment.metadata.get("image_name") or request.environment.handle
        if image_name is None or image_name == "":
            image_name = deployment.get("image", "")
        if not isinstance(image_name, str):
            raise ValueError(f"task {task.task_id!r} image_name must be a string")
        deployment_type = deployment.get("type", "docker")
        if deployment_type == "docker" and not image_name:
            raise ValueError(
                f"task {task.task_id!r} needs image_name for Docker deployment; "
                "provide it in the task payload or EnvironmentHandle"
            )

        repo_name = self._payload_value(task, "repo_name")
        base_commit = self._payload_value(task, "base_commit")
        extra_fields = self._payload_value(task, "extra_fields")
        if repo_name is None:
            repo_name = ""
        if base_commit is None:
            base_commit = "HEAD"
        if extra_fields is None:
            extra_fields = {}
        if not isinstance(repo_name, str) or not isinstance(base_commit, str):
            raise ValueError(f"task {task.task_id!r} repo_name and base_commit must be strings")
        if not isinstance(extra_fields, Mapping):
            raise ValueError(f"task {task.task_id!r} extra_fields must be a mapping")

        return {
            "instance_id": task.task_id,
            "problem_statement": statement,
            "image_name": image_name,
            "repo_name": repo_name,
            "base_commit": base_commit,
            "extra_fields": dict(extra_fields),
        }

    def _load_native_config(self) -> dict[str, Any]:
        try:
            payload = yaml.safe_load(self.native_config_path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError) as error:
            raise ValueError(f"cannot read SWE-agent config {self.native_config_path}: {error}") from error
        if not isinstance(payload, dict):
            raise ValueError(f"SWE-agent config must be a YAML mapping: {self.native_config_path}")
        return payload

    def _write_runtime_config(
        self,
        runtime_path: Path,
        *,
        task_file: Path,
        output_dir: Path,
        request: RunRequest,
    ) -> None:
        payload = self._load_native_config()
        original_instances = payload.get("instances", {})
        if not isinstance(original_instances, dict):
            original_instances = {}
        deployment = original_instances.get("deployment")
        if deployment is not None and not isinstance(deployment, dict):
            raise ValueError("SWE-agent config instances.deployment must be a mapping")
        deployment = copy.deepcopy(deployment) if deployment is not None else {}
        environment_deployment = request.environment.metadata.get("deployment")
        if environment_deployment is not None:
            if not isinstance(environment_deployment, Mapping):
                raise ValueError("environment.metadata.deployment must be a mapping")
            deployment.update(environment_deployment)

        file_instances: dict[str, Any] = {
            "type": "file",
            "simple": True,
            "path": str(task_file.resolve()),
        }
        if deployment:
            file_instances["deployment"] = deployment
        for key in ("filter", "slice", "shuffle"):
            if key in original_instances:
                file_instances[key] = original_instances[key]
        payload["instances"] = file_instances
        payload["output_dir"] = str(output_dir.resolve())

        agent = payload.get("agent")
        if not isinstance(agent, dict):
            raise ValueError("SWE-agent config must contain an 'agent' mapping")
        model_config = agent.get("model")
        if not isinstance(model_config, dict):
            raise ValueError("SWE-agent config must contain an 'agent.model' mapping")
        configured_api_key = model_config.get("api_key")
        if (
            isinstance(configured_api_key, str)
            and configured_api_key
            and not configured_api_key.startswith("$")
        ):
            raise ValueError(
                "SWE-agent config agent.model.api_key must use an environment reference "
                "(for example '$MODEL_API_KEY'), never a literal secret"
            )
        self._apply_model_binding(model_config, request.model)

        for key, value in self.batch_options.items():
            payload[key] = value
        self._apply_harness_options(payload, request.harness_options)

        serialized = yaml.safe_dump(payload, sort_keys=False, allow_unicode=True)
        temporary = runtime_path.with_suffix(runtime_path.suffix + ".tmp")
        temporary.write_text(serialized, encoding="utf-8")
        temporary.replace(runtime_path)

    def _apply_harness_options(
        self, payload: dict[str, Any], options: Mapping[str, Any]
    ) -> None:
        if not options:
            return
        allowed_run_batch = set(_BATCH_OPTIONS)
        run_batch = options.get("run_batch", {})
        agent_options = options.get("agent", {})
        if not isinstance(run_batch, Mapping):
            raise ValueError("harness_options.run_batch must be a mapping")
        if not isinstance(agent_options, Mapping):
            raise ValueError("harness_options.agent must be a mapping")
        unknown = sorted(set(options) - {"run_batch", "agent"})
        if unknown:
            raise ValueError(f"unsupported SWE-agent harness_options keys: {unknown}")
        invalid_run_options = sorted(set(run_batch) - allowed_run_batch)
        if invalid_run_options:
            raise ValueError(
                f"unsupported SWE-agent run_batch options: {invalid_run_options}"
            )
        for key, value in run_batch.items():
            payload[key] = value
        if agent_options:
            agent = payload.get("agent")
            if not isinstance(agent, dict):
                raise ValueError("SWE-agent runtime config has no agent mapping")
            if "model" in agent_options:
                raise ValueError(
                    "agent.model is controlled by ModelBinding and cannot be overridden"
                )
            agent.update(agent_options)

    def _apply_model_binding(self, model_config: dict[str, Any], binding: ModelBinding) -> None:
        for native_field, source in self.model_fields.items():
            if source == "endpoint":
                value: Any = binding.endpoint
            elif source == "credential_env":
                value = binding.credential_env
                if native_field == "api_key" and value:
                    if not _SAFE_ENV_NAME.fullmatch(value):
                        raise ValueError(
                            "ModelBinding.credential_env must be an environment variable name"
                        )
                    value = f"${value}"
            elif source == "plugin_id":
                value = binding.plugin_id
            elif source.startswith("options."):
                value = binding.options.get(source.removeprefix("options."))
            else:
                raise ValueError(
                    f"unsupported model_fields source {source!r}; use endpoint, credential_env, "
                    "plugin_id, or options.<field>"
                )
            if value is None:
                if native_field == "api_key" and source == "credential_env":
                    model_config.pop(native_field, None)
                continue
            if native_field == "api_key" and source != "credential_env":
                raise ValueError(
                    "native api_key must be mapped from credential_env, not a literal value"
                )
            model_config[native_field] = value

        if not isinstance(model_config.get("name"), str) or not model_config["name"].strip():
            raise ValueError(
                "SWE-agent model name is missing; provide ModelBinding.options['name'] "
                "or map agent.model.name explicitly"
            )

    @staticmethod
    def _write_json(path: Path, payload: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        temporary.replace(path)


def create(config: Mapping[str, Any]) -> SWEAgentHarness:
    """Plugin factory used by ``PluginRegistry``."""
    return SWEAgentHarness(config)


def validate_batch_outputs(
    *,
    expected_ids: Sequence[str],
    output_dir: Path,
    process_returncode: int | None,
    process_error: str | None,
    log_refs: Mapping[str, str],
) -> tuple[list[RunArtifact], list[str]]:
    """Validate native status/trajectory files and return one record per task."""
    batch_errors: list[str] = []
    statuses, status_errors = _load_batch_statuses(output_dir)
    batch_errors.extend(status_errors)

    expected_set = set(expected_ids)
    reported_set = set(statuses)
    missing = sorted(expected_set - reported_set)
    unexpected = sorted(reported_set - expected_set)
    if missing:
        batch_errors.append(f"instances missing from batch status report: {', '.join(missing)}")
    if unexpected:
        batch_errors.append(f"unexpected instances in batch status report: {', '.join(unexpected)}")
    if process_error:
        batch_errors.append(process_error)

    artifacts: list[RunArtifact] = []
    for task_id in expected_ids:
        status = statuses.get(task_id)
        errors: list[str] = []
        refs = {"stdout": log_refs["stdout"], "stderr": log_refs["stderr"]}
        metadata: dict[str, Any] = {
            "harness": "sweagent",
            "process_returncode": process_returncode,
            "reported_exit_status": status,
            "batch_errors": list(batch_errors),
        }
        trajectory_path = output_dir / task_id / f"{task_id}.traj"
        patch_path = output_dir / task_id / f"{task_id}.patch"
        if trajectory_path.is_file():
            refs["trajectory"] = str(trajectory_path.resolve())
        if patch_path.is_file():
            refs["patch"] = str(patch_path.resolve())

        trajectory = _load_trajectory(trajectory_path, task_id, errors)
        if trajectory is not None:
            info = trajectory.get("info")
            trajectory_status = info.get("exit_status") if isinstance(info, dict) else None
            metadata["trajectory_exit_status"] = trajectory_status
            if status is not None and not _status_matches(status, trajectory_status):
                errors.append(
                    f"exit status mismatch: batch={status!r}, trajectory={trajectory_status!r}"
                )
        elif status is None:
            errors.append("no status was reported for this task")

        if status is not None and status.casefold().startswith("uncaught "):
            errors.append(f"SWE-agent reported an uncaught exception: {status}")
        if process_error and process_returncode is None and not errors:
            errors.append(process_error)

        if errors:
            is_invalid = status is None or any(
                "trajectory" in error or "mismatch" in error for error in errors
            )
            artifact_status = "invalid" if is_invalid else "error"
            artifact_error = "; ".join(errors)
        elif status is None:
            artifact_status = "invalid"
            artifact_error = "no status was reported for this task"
        else:
            artifact_status = status
            artifact_error = None

        artifacts.append(
            RunArtifact(
                task_id=task_id,
                status=artifact_status,
                artifact_refs=refs,
                metadata=metadata,
                error=artifact_error,
            )
        )
    return artifacts, batch_errors


def _load_batch_statuses(output_dir: Path) -> tuple[dict[str, str], list[str]]:
    status_path = output_dir / "run_batch_exit_statuses.yaml"
    if not status_path.is_file():
        return {}, [f"batch status report not found: {status_path}"]
    try:
        payload = yaml.safe_load(status_path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        return {}, [f"cannot parse batch status report {status_path}: {error}"]
    grouped = payload.get("instances_by_exit_status") if isinstance(payload, dict) else None
    if not isinstance(grouped, dict):
        return {}, ["batch status report has no instances_by_exit_status mapping"]

    statuses: dict[str, str] = {}
    errors: list[str] = []
    for raw_status, raw_instance_ids in grouped.items():
        status = str(raw_status) if raw_status is not None else "unknown_exit"
        if not isinstance(raw_instance_ids, list):
            errors.append(f"batch status {status!r} does not contain an instance list")
            continue
        for raw_id in raw_instance_ids:
            task_id = str(raw_id)
            if task_id in statuses:
                errors.append(f"instance appears under multiple batch statuses: {task_id}")
                continue
            statuses[task_id] = status
    return statuses, errors


def _load_trajectory(path: Path, expected_id: str, errors: list[str]) -> dict[str, Any] | None:
    if not path.is_file():
        errors.append(f"trajectory not found: {path}")
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        errors.append(f"cannot parse trajectory {path}: {error}")
        return None
    if not isinstance(payload, dict):
        errors.append(f"trajectory is not a JSON object: {path}")
        return None
    if payload.get("environment") != expected_id:
        errors.append(
            f"trajectory identity mismatch: expected {expected_id!r}, "
            f"got {payload.get('environment')!r}"
        )
    info = payload.get("info")
    if not isinstance(info, dict) or not isinstance(info.get("exit_status"), str):
        errors.append("trajectory has no string info.exit_status")
    if not isinstance(payload.get("trajectory"), list):
        errors.append("trajectory has no trajectory list")
    return payload


def _status_matches(reported: str, trajectory_status: Any) -> bool:
    if not isinstance(trajectory_status, str):
        return False
    return reported == trajectory_status or reported == f"skipped ({trajectory_status})"


def _group_statuses(artifacts: Sequence[RunArtifact]) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = {}
    for artifact in artifacts:
        grouped.setdefault(artifact.status, []).append(artifact.task_id)
    return grouped
