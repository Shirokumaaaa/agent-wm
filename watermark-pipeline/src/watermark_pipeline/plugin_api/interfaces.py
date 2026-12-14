"""Plugin interfaces. Implementations are loaded by configured plugin ID."""

from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

from ..core.contracts import (
    EnvironmentHandle,
    KeyMaterial,
    ModelBinding,
    PluginDescriptor,
    RunArtifact,
    RunRequest,
    TaskRecord,
)


class PluginMetadata(Protocol):
    @property
    def descriptor(self) -> PluginDescriptor: ...


class TaskSourcePlugin(PluginMetadata, Protocol):
    def load(self, config: Mapping[str, Any]) -> Iterable[TaskRecord]: ...


class ModelBackendPlugin(PluginMetadata, Protocol):
    def prepare(self, config: Mapping[str, Any]) -> ModelBinding: ...


class EnvironmentPlugin(PluginMetadata, Protocol):
    def prepare(
        self, task: TaskRecord, config: Mapping[str, Any], output_dir: Path
    ) -> EnvironmentHandle: ...

    def cleanup(self, environment: EnvironmentHandle) -> None: ...


class HarnessPlugin(PluginMetadata, Protocol):
    def execute(self, request: RunRequest) -> RunArtifact: ...


class BatchHarnessPlugin(HarnessPlugin, Protocol):
    """Optional batch interface for harnesses with native batch execution."""

    def execute_batch(self, requests: Sequence[RunRequest]) -> list[RunArtifact]: ...


class ProblemKeyPlugin(PluginMetadata, Protocol):
    def resolve(self, task: TaskRecord, config: Mapping[str, Any]) -> str: ...


class KeyBuilderPlugin(PluginMetadata, Protocol):
    def build(
        self,
        task: TaskRecord,
        run: RunArtifact,
        problem_key: str,
        config: Mapping[str, Any],
    ) -> KeyMaterial: ...
