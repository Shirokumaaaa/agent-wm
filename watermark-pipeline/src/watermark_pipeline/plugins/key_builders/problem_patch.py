"""Build a problem-head plus patch-tail key from one task run."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ...core.contracts import KeyMaterial, PluginDescriptor, RunArtifact, TaskRecord


class ProblemPatchKeyBuilder:
    """Extract the patch and serialize it with the resolved problem key."""

    descriptor = PluginDescriptor(
        category="key_builder",
        plugin_id="problem-patch",
        api_version="1.0",
        task_types=("software_issue", "swe_task"),
        input_kinds=("task_record", "run_artifact", "problem_key"),
        output_kinds=("key_material",),
    )

    def build(
        self,
        task: TaskRecord,
        run: RunArtifact,
        problem_key: str,
        config: Mapping[str, Any],
    ) -> KeyMaterial:
        if not isinstance(problem_key, str) or not problem_key.strip():
            raise ValueError("problem-patch key builder requires a non-empty problem_key")

        version = config.get("serialization_version", "problem-patch-json-v1")
        if not isinstance(version, str) or not version.strip():
            raise ValueError("key builder 'serialization_version' must be non-empty text")
        patch_ref_name = config.get("patch_ref", "patch")
        if not isinstance(patch_ref_name, str) or not patch_ref_name.strip():
            raise ValueError("key builder 'patch_ref' must be a non-empty string")

        patch_ref = run.artifact_refs.get(patch_ref_name)
        if not isinstance(patch_ref, str) or not patch_ref.strip():
            return self._unavailable(
                task,
                run,
                problem_key,
                version=version.strip(),
                status="missing",
                reason=run.error or f"run artifact has no {patch_ref_name!r} reference",
            )

        patch_path = Path(patch_ref).expanduser().resolve()
        try:
            patch = patch_path.read_bytes().decode("utf-8")
        except OSError as error:
            return self._unavailable(
                task,
                run,
                problem_key,
                version=version.strip(),
                status="unreadable",
                reason=str(error),
                artifact_path=str(patch_path),
            )
        except UnicodeDecodeError as error:
            return self._unavailable(
                task,
                run,
                problem_key,
                version=version.strip(),
                status="unreadable",
                reason=f"patch is not valid UTF-8: {error}",
                artifact_path=str(patch_path),
            )

        if not patch.strip():
            return self._unavailable(
                task,
                run,
                problem_key,
                version=version.strip(),
                status="empty",
                reason="patch artifact is empty",
                artifact_path=str(patch_path),
            )

        canonical_patch = canonicalize_patch(patch)
        canonicalization = "patch-lf-final-newline-v1"
        document = {
            "format": "watermark-pipeline-key",
            "version": version.strip(),
            "problem_key": problem_key,
            "outcome_type": "patch",
            "outcome_canonicalization": canonicalization,
            "outcome": canonical_patch,
        }
        serialized = json.dumps(
            document,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        components = {
            "task_id": task.task_id,
            "problem_key": problem_key,
            "outcome_status": "available",
            "run_status": run.status,
            "serialization_version": version.strip(),
            "outcome_canonicalization": canonicalization,
            "outcome_artifacts": {"patch": str(patch_path)},
        }
        if "training_included" in task.metadata:
            components["training_included"] = task.metadata["training_included"]
        return KeyMaterial(
            builder_id=self.descriptor.plugin_id,
            serialized=serialized,
            components=components,
        )

    def _unavailable(
        self,
        task: TaskRecord,
        run: RunArtifact,
        problem_key: str,
        *,
        version: str,
        status: str,
        reason: str,
        artifact_path: str | None = None,
    ) -> KeyMaterial:
        refs = {"patch": artifact_path} if artifact_path else {}
        components = {
            "task_id": task.task_id,
            "problem_key": problem_key,
            "outcome_status": status,
            "run_status": run.status,
            "serialization_version": version,
            "outcome_artifacts": refs,
            "reason": reason,
        }
        if "training_included" in task.metadata:
            components["training_included"] = task.metadata["training_included"]
        return KeyMaterial(
            builder_id=self.descriptor.plugin_id,
            serialized=b"",
            components=components,
        )


def canonicalize_patch(patch: str) -> str:
    """Normalize line endings and terminal newline, preserving patch content."""
    if not isinstance(patch, str):
        raise TypeError("patch must be text")
    normalized = patch.replace("\r\n", "\n").replace("\r", "\n")
    return normalized.rstrip("\n") + "\n"


def create(config: Mapping[str, Any]) -> ProblemPatchKeyBuilder:
    """Plugin factory used by ``PluginRegistry``."""
    for name, default in (
        ("serialization_version", "problem-patch-json-v1"),
        ("patch_ref", "patch"),
    ):
        value = config.get(name, default)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"key builder {name!r} must be non-empty text")
    return ProblemPatchKeyBuilder()
