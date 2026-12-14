from __future__ import annotations

import json
import re
import stat
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path

import yaml

from watermark_pipeline.core.contracts import (
    EnvironmentHandle,
    ModelBinding,
    RunRequest,
    TaskRecord,
)
from watermark_pipeline.core.execution import execute, execute_batch
from watermark_pipeline.plugins.harnesses.sweagent import (
    SWEAgentHarness,
    validate_batch_outputs,
)


@contextmanager
def _assert_raises(error_type: type[BaseException], pattern: str):
    try:
        yield
    except error_type as error:
        if not re.search(pattern, str(error)):
            raise AssertionError(f"{error!r} does not match {pattern!r}") from error
    else:
        raise AssertionError(f"expected {error_type.__name__} matching {pattern!r}")


def _write_native_config(path: Path) -> Path:
    path.write_text(
        yaml.safe_dump(
            {
                "instances": {
                    "type": "file",
                    "simple": True,
                    "path": "/original/tasks.json",
                    "deployment": {"type": "dummy"},
                },
                "agent": {"model": {"name": "old-model", "temperature": 0.4}},
                "num_workers": 3,
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return path


def _write_fake_sweagent(path: Path) -> Path:
    script = f"#!{sys.executable}\n" + r'''import json
import sys
from pathlib import Path
import yaml

assert sys.argv[1] == "run-batch"
config_path = Path(sys.argv[sys.argv.index("--config") + 1])
config = yaml.safe_load(config_path.read_text())
task_file = Path(config["instances"]["path"])
instances = json.loads(task_file.read_text())
output_dir = Path(config["output_dir"])
output_dir.mkdir(parents=True, exist_ok=True)
(output_dir.parent / "fake_cli_observed.json").write_text(json.dumps({
    "config": config,
    "instances": instances,
}, indent=2))
statuses = {"submitted": []}
for instance in instances:
    instance_id = instance["instance_id"]
    statuses["submitted"].append(instance_id)
    instance_dir = output_dir / instance_id
    instance_dir.mkdir(parents=True, exist_ok=True)
    trajectory = {
        "environment": instance_id,
        "info": {"exit_status": "submitted", "submission": "diff --git a/x b/x\n"},
        "trajectory": [{"role": "assistant", "content": "submit"}],
    }
    (instance_dir / f"{instance_id}.traj").write_text(json.dumps(trajectory))
    (instance_dir / f"{instance_id}.patch").write_text(trajectory["info"]["submission"])
(output_dir / "run_batch_exit_statuses.yaml").write_text(
    yaml.safe_dump({"instances_by_exit_status": statuses})
)
print("fake native CLI finished")
'''
    path.write_text(script, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def _request(task_id: str, output_dir: Path, *, model: ModelBinding | None = None) -> RunRequest:
    task = TaskRecord(
        task_id=task_id,
        task_type="software_issue",
        payload={
            "statement": f"Fix issue {task_id}",
            "container": "test-image:latest",
            "repository": "testbed",
            "commit": "abc123",
            "extra": {"issue_number": 3},
        },
    )
    return RunRequest(
        task=task,
        model=model
        or ModelBinding(
            plugin_id="openai-compatible",
            endpoint="http://127.0.0.1:8000/v1",
            credential_env="MODEL_API_KEY",
            options={"name": "openai/qwen-test", "temperature": 0.0},
        ),
        environment=EnvironmentHandle(
            plugin_id="docker-cli", handle="", metadata={"image_name": "fallback-image"}
        ),
        harness_options={},
        output_dir=output_dir,
    )


def _harness(tmp_path: Path) -> tuple[SWEAgentHarness, Path]:
    project_dir = tmp_path / "swe-agent-project"
    project_dir.mkdir()
    native_config = _write_native_config(project_dir / "config.yaml")
    executable = _write_fake_sweagent(tmp_path / "fake-sweagent")
    harness = SWEAgentHarness(
        {
            "executable": str(executable),
            "project_dir": str(project_dir),
            "config": "config.yaml",
            "task_fields": {
                "problem_statement": "statement",
                "image_name": "container",
                "repo_name": "repository",
                "base_commit": "commit",
                "extra_fields": "extra",
            },
            "model_fields": {"temperature": "options.temperature"},
            "num_workers": 1,
        }
    )
    return harness, native_config


def _test_execute_batch_calls_native_cli_and_validates_outputs(tmp_path: Path) -> None:
    harness, original_config = _harness(tmp_path)
    output_dir = tmp_path / "run"
    requests = [_request("issue-1", output_dir), _request("issue-2", output_dir)]

    artifacts = execute_batch(harness, requests)

    assert [artifact.task_id for artifact in artifacts] == ["issue-1", "issue-2"]
    assert all(artifact.status == "submitted" and artifact.error is None for artifact in artifacts)
    assert all(Path(artifact.artifact_refs["trajectory"]).is_file() for artifact in artifacts)
    assert all(Path(artifact.artifact_refs["patch"]).is_file() for artifact in artifacts)
    assert (output_dir / "sweagent.stdout.log").read_text().strip() == "fake native CLI finished"

    observed = json.loads((output_dir / "fake_cli_observed.json").read_text())
    runtime = observed["config"]
    assert runtime["instances"]["type"] == "file"
    assert runtime["instances"]["simple"] is True
    assert runtime["instances"]["deployment"] == {"type": "dummy"}
    assert runtime["instances"]["path"].endswith("/.sweagent/instances.json")
    assert runtime["output_dir"].endswith("/trajectories")
    assert runtime["agent"]["model"]["name"] == "openai/qwen-test"
    assert runtime["agent"]["model"]["api_base"] == "http://127.0.0.1:8000/v1"
    assert runtime["agent"]["model"]["api_key"] == "$MODEL_API_KEY"
    assert runtime["agent"]["model"]["temperature"] == 0.0
    assert runtime["num_workers"] == 1

    first_instance = observed["instances"][0]
    assert first_instance == {
        "instance_id": "issue-1",
        "problem_statement": "Fix issue issue-1",
        "image_name": "test-image:latest",
        "repo_name": "testbed",
        "base_commit": "abc123",
        "extra_fields": {"issue_number": 3},
    }
    assert yaml.safe_load(original_config.read_text())["instances"]["path"] == "/original/tasks.json"
    runtime_text = (output_dir / ".sweagent" / "run-batch.yaml").read_text()
    assert "MODEL_API_KEY" in runtime_text
    assert "actual-secret" not in runtime_text


def _test_execute_single_uses_batch_protocol(tmp_path: Path) -> None:
    harness, _ = _harness(tmp_path)

    artifact = execute(harness, _request("one-task", tmp_path / "run"))

    assert artifact.status == "submitted"
    assert artifact.error is None
    assert artifact.metadata["process_returncode"] == 0


def _test_harness_options_are_applied_only_to_native_supported_fields(tmp_path: Path) -> None:
    harness, _ = _harness(tmp_path)
    request = _request("options", tmp_path / "run")
    request = RunRequest(
        task=request.task,
        model=request.model,
        environment=request.environment,
        harness_options={"run_batch": {"raise_exceptions": True}, "agent": {"max_requeries": 2}},
        output_dir=request.output_dir,
    )

    artifact = harness.execute(request)
    observed = json.loads((request.output_dir / "fake_cli_observed.json").read_text())
    assert artifact.status == "submitted"
    assert observed["config"]["raise_exceptions"] is True
    assert observed["config"]["agent"]["max_requeries"] == 2


def _test_rejects_duplicate_or_unsafe_task_ids_before_launch(tmp_path: Path) -> None:
    harness, _ = _harness(tmp_path)
    output_dir = tmp_path / "run"

    with _assert_raises(ValueError, "duplicate SWE-agent task IDs"):
        harness.execute_batch([_request("same", output_dir), _request("same", output_dir)])
    with _assert_raises(ValueError, "safe path components"):
        harness.execute(_request("../escape", output_dir))
    assert not output_dir.exists()


def _test_rejects_incompatible_native_batch(tmp_path: Path) -> None:
    harness, _ = _harness(tmp_path)
    output_dir = tmp_path / "run"
    first = _request("first", output_dir)
    second = _request(
        "second",
        output_dir,
        model=ModelBinding(
            plugin_id="other-model",
            options={"name": "other"},
        ),
    )

    with _assert_raises(ValueError, "share one model binding"):
        harness.execute_batch([first, second])


def _test_existing_trajectory_output_requires_explicit_redo(tmp_path: Path) -> None:
    harness, _ = _harness(tmp_path)
    output_dir = tmp_path / "run"
    trajectory_dir = output_dir / "trajectories"
    trajectory_dir.mkdir(parents=True)
    (trajectory_dir / "old-result").write_text("keep")

    with _assert_raises(ValueError, "trajectory output already exists"):
        harness.execute(_request("new-task", output_dir))
    assert (trajectory_dir / "old-result").read_text() == "keep"


def _test_validator_flags_missing_or_mismatched_native_results(tmp_path: Path) -> None:
    output_dir = tmp_path / "trajectories"
    output_dir.mkdir()
    (output_dir / "run_batch_exit_statuses.yaml").write_text(
        yaml.safe_dump({"instances_by_exit_status": {"submitted": ["expected", "extra"]}}),
        encoding="utf-8",
    )
    instance_dir = output_dir / "expected"
    instance_dir.mkdir()
    (instance_dir / "expected.traj").write_text(
        json.dumps(
            {
                "environment": "wrong-id",
                "info": {"exit_status": "submitted"},
                "trajectory": [],
            }
        ),
        encoding="utf-8",
    )

    artifacts, batch_errors = validate_batch_outputs(
        expected_ids=["expected", "missing"],
        output_dir=output_dir,
        process_returncode=0,
        process_error=None,
        log_refs={"stdout": "stdout.log", "stderr": "stderr.log"},
    )

    assert any("missing from batch status" in error for error in batch_errors)
    assert any("unexpected instances" in error for error in batch_errors)
    assert artifacts[0].status == "invalid"
    assert "identity mismatch" in (artifacts[0].error or "")
    assert artifacts[1].status == "invalid"
    assert "no status was reported" in (artifacts[1].error or "")


def _test_validator_rejects_trajectory_with_null_info(tmp_path: Path) -> None:
    output_dir = tmp_path / "trajectories"
    instance_dir = output_dir / "null-info"
    instance_dir.mkdir(parents=True)
    (output_dir / "run_batch_exit_statuses.yaml").write_text(
        yaml.safe_dump({"instances_by_exit_status": {"submitted": ["null-info"]}}),
        encoding="utf-8",
    )
    (instance_dir / "null-info.traj").write_text(
        json.dumps({"environment": "null-info", "info": None, "trajectory": []}),
        encoding="utf-8",
    )

    artifacts, _ = validate_batch_outputs(
        expected_ids=["null-info"],
        output_dir=output_dir,
        process_returncode=0,
        process_error=None,
        log_refs={"stdout": "stdout.log", "stderr": "stderr.log"},
    )

    assert artifacts[0].status == "invalid"
    assert "info.exit_status" in (artifacts[0].error or "")


def _test_plaintext_model_key_in_native_config_is_rejected(tmp_path: Path) -> None:
    harness, native_config = _harness(tmp_path)
    config = yaml.safe_load(native_config.read_text())
    config["agent"]["model"]["api_key"] = "plain-text-secret"
    native_config.write_text(yaml.safe_dump(config), encoding="utf-8")

    with _assert_raises(ValueError, "never a literal secret"):
        harness.execute(_request("no-key-leak", tmp_path / "run"))


class SWEAgentHarnessTests(unittest.TestCase):
    def setUp(self) -> None:
        self._temporary_directory = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._temporary_directory.name)

    def tearDown(self) -> None:
        self._temporary_directory.cleanup()

    def test_execute_batch_calls_native_cli_and_validates_outputs(self) -> None:
        _test_execute_batch_calls_native_cli_and_validates_outputs(self.tmp_path)

    def test_execute_single_uses_batch_protocol(self) -> None:
        _test_execute_single_uses_batch_protocol(self.tmp_path)

    def test_harness_options_are_applied_only_to_native_supported_fields(self) -> None:
        _test_harness_options_are_applied_only_to_native_supported_fields(self.tmp_path)

    def test_rejects_duplicate_or_unsafe_task_ids_before_launch(self) -> None:
        _test_rejects_duplicate_or_unsafe_task_ids_before_launch(self.tmp_path)

    def test_rejects_incompatible_native_batch(self) -> None:
        _test_rejects_incompatible_native_batch(self.tmp_path)

    def test_existing_trajectory_output_requires_explicit_redo(self) -> None:
        _test_existing_trajectory_output_requires_explicit_redo(self.tmp_path)

    def test_validator_flags_missing_or_mismatched_native_results(self) -> None:
        _test_validator_flags_missing_or_mismatched_native_results(self.tmp_path)

    def test_validator_rejects_trajectory_with_null_info(self) -> None:
        _test_validator_rejects_trajectory_with_null_info(self.tmp_path)

    def test_plaintext_model_key_in_native_config_is_rejected(self) -> None:
        _test_plaintext_model_key_in_native_config_is_rejected(self.tmp_path)
