"""Map a user-supplied image and Docker settings to native harness input.

The environment plugin does not start containers. For SWE-agent, native
SWE-ReX owns container creation and cleanup; this adapter supplies the image
and deployment settings through ``EnvironmentHandle``.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ...core.contracts import EnvironmentHandle, PluginDescriptor, TaskRecord


_MISSING = object()


class DockerCliEnvironment:
    descriptor = PluginDescriptor(
        category="environment",
        plugin_id="docker-cli",
        api_version="1.0",
        task_types=("software_issue", "swe_task"),
        input_kinds=("task_record", "environment_config"),
        output_kinds=("environment_handle",),
    )

    def prepare(
        self,
        task: TaskRecord,
        config: Mapping[str, Any],
        output_dir: Path,
    ) -> EnvironmentHandle:
        del output_dir
        image_field = config.get("image_field", "image_name")
        if not isinstance(image_field, str) or not image_field.strip():
            raise ValueError("Docker environment 'image_field' must be non-empty text")

        image = _lookup(task.payload, image_field.strip())
        if image is _MISSING or image is None or image == "":
            image = None

        raw_deployment = config.get("deployment", {})
        if not isinstance(raw_deployment, Mapping):
            raise ValueError("Docker environment 'deployment' must be a mapping")
        deployment = dict(raw_deployment)
        if image is None:
            image = config.get("image") or deployment.get("image")
        if image is not None and (not isinstance(image, str) or not image.strip()):
            raise ValueError(
                f"task {task.task_id!r} image value must be non-empty text when set"
            )
        if isinstance(image, str):
            image = image.strip()

        deployment_type = config.get("deployment_type", "docker")
        if not isinstance(deployment_type, str) or not deployment_type.strip():
            raise ValueError("Docker environment 'deployment_type' must be non-empty text")
        deployment.setdefault("type", deployment_type.strip())
        if not isinstance(deployment.get("type"), str) or not deployment["type"].strip():
            raise ValueError("Docker environment deployment.type must be non-empty text")
        deployment["type"] = deployment["type"].strip()
        if deployment["type"] == "docker" and not image:
            raise ValueError(
                f"task {task.task_id!r} has no image_name; set it in the task payload "
                "or configure [plugins.environment].image"
            )

        handle = image or f"{deployment['type']}:{task.task_type}"
        return EnvironmentHandle(
            plugin_id=self.descriptor.plugin_id,
            handle=handle,
            metadata={
                "image_name": image,
                "deployment": deployment,
            },
        )

    def cleanup(self, environment: EnvironmentHandle) -> None:
        # SWE-agent/SWE-ReX owns the deployment lifecycle for this adapter.
        del environment


def _lookup(value: Any, field_path: str) -> Any:
    current = value
    for part in field_path.split("."):
        if not isinstance(current, Mapping) or part not in current:
            return _MISSING
        current = current[part]
    return current


def create(config: Mapping[str, Any]) -> DockerCliEnvironment:
    del config
    return DockerCliEnvironment()
