"""Domain-neutral records exchanged between the core and plugins."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping


@dataclass(frozen=True)
class PluginDescriptor:
    category: str
    plugin_id: str
    api_version: str
    task_types: tuple[str, ...] = ()
    input_kinds: tuple[str, ...] = ()
    output_kinds: tuple[str, ...] = ()


@dataclass(frozen=True)
class TaskRecord:
    task_id: str
    task_type: str
    payload: Mapping[str, Any]
    problem_key: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ModelBinding:
    plugin_id: str
    endpoint: str | None = None
    credential_env: str | None = None
    options: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EnvironmentHandle:
    plugin_id: str
    handle: str
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RunRequest:
    task: TaskRecord
    model: ModelBinding
    environment: EnvironmentHandle
    harness_options: Mapping[str, Any]
    output_dir: Path


@dataclass(frozen=True)
class RunArtifact:
    task_id: str
    status: str
    artifact_refs: Mapping[str, str] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)
    error: str | None = None


@dataclass(frozen=True)
class KeyMaterial:
    builder_id: str
    serialized: bytes
    components: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DetectionParameters:
    watermark_message: str
    key_refs: Mapping[str, str]
    code_modulus: int
    detection_modulus: int
    target: int = 0
    algorithm_version: str = ""


@dataclass(frozen=True)
class SampleResult:
    task_id: str
    run_status: str
    outcome_status: str
    hit: bool | None
    selected_index: int | None = None
    encoded_code: str | None = None
    key_components: Mapping[str, Any] = field(default_factory=dict)
    predicate_value: int | None = None
    reason: str | None = None
    observed_signs: str | None = None
    target_signs: str | None = None
    plane_scores: tuple[float, ...] = ()
    plane_margins: tuple[float, ...] = ()
    plane_target_margins: tuple[float, ...] = ()
    margin_satisfied: bool | None = None
    rewrite_attempts: int = 0
    rewrite_rounds: int = 0
    sentence_count: int = 0
    sentence_target_margins: tuple[tuple[float, ...], ...] = ()
    rewrite_trace: tuple[Mapping[str, Any], ...] = ()
