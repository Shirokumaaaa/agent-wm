"""Pipeline configuration loading and preflight validation."""

from __future__ import annotations

import os
import re
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any


_SAFE_ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_ENV_REFERENCE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def load_config(path: Path) -> dict[str, Any]:
    with path.open("rb") as stream:
        config = tomllib.load(stream)
    return _expand_environment(config)


def _expand_environment(value: Any) -> Any:
    if isinstance(value, str):
        def replace(match: re.Match[str]) -> str:
            name = match.group(1)
            replacement = os.environ.get(name)
            if replacement is None:
                raise ValueError(f"configuration references unset environment variable {name}")
            return replacement

        return _ENV_REFERENCE.sub(replace, value)
    if isinstance(value, list):
        return [_expand_environment(item) for item in value]
    if isinstance(value, dict):
        return {key: _expand_environment(item) for key, item in value.items()}
    return value


def validate_config(config: Mapping[str, Any], *, mode: str = "run") -> None:
    """Validate pipeline-level configuration before creating runtime resources."""
    if mode not in {"run", "detect"}:
        raise ValueError("pipeline mode must be 'run' or 'detect'")

    plugins = config.get("plugins")
    if not isinstance(plugins, Mapping):
        raise ValueError("configuration must contain a [plugins] table")

    required = ["key_builder"]
    if mode == "run":
        required.extend(("task_source", "model_backend", "harness", "environment"))
    for category in required:
        _validate_plugin_table(plugins, category)
    if "problem_key" in plugins:
        _validate_plugin_table(plugins, "problem_key")

    detector = config.get("detector")
    if not isinstance(detector, Mapping):
        raise ValueError("configuration must contain a [detector] table")
    for name in ("watermark_env", "key_1_env", "key_2_env", "key_3_env"):
        value = detector.get(name)
        if not isinstance(value, str) or not _SAFE_ENV_NAME.fullmatch(value):
            raise ValueError(
                f"[detector].{name} must be the name of an environment variable"
            )

    _positive_integer(detector.get("code_modulus"), "code_modulus")
    detection_modulus = _positive_integer(
        detector.get("detection_modulus"), "detection_modulus"
    )
    target = detector.get("target", 0)
    if (
        isinstance(target, bool)
        or not isinstance(target, int)
        or not 0 <= target < detection_modulus
    ):
        raise ValueError("[detector].target must be in [0, detection_modulus)")
    if mode == "run":
        run = config.get("run")
        if not isinstance(run, Mapping):
            raise ValueError("configuration must contain a [run] table")
        for name in ("output_root", "output_name"):
            value = run.get(name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"[run].{name} must be non-empty text")
    else:
        detect = config.get("detect")
        if not isinstance(detect, Mapping):
            raise ValueError("offline detection requires a [detect] table")
        input_mode = detect.get("input_mode", "run_artifacts")
        if input_mode == "run_artifacts":
            run_dir = detect.get("run_dir")
            if not isinstance(run_dir, str) or not run_dir.strip():
                raise ValueError("[detect].run_dir must name a previous run directory")
        elif input_mode == "task_source":
            _validate_plugin_table(plugins, "task_source")
            output_dir = detect.get("output_dir")
            if not isinstance(output_dir, str) or not output_dir.strip():
                raise ValueError(
                    "[detect].output_dir is required when input_mode = 'task_source'"
                )
        else:
            raise ValueError(
                "[detect].input_mode must be 'run_artifacts' or 'task_source'"
            )


def _validate_plugin_table(plugins: Mapping[str, Any], category: str) -> None:
    section = plugins.get(category)
    if not isinstance(section, Mapping):
        raise ValueError(f"configuration must contain a [plugins.{category}] table")
    plugin_id = section.get("id")
    if not isinstance(plugin_id, str) or not plugin_id.strip():
        raise ValueError(f"[plugins.{category}] requires a non-empty 'id'")
    factory = section.get("factory")
    if factory is not None and (
        not isinstance(factory, str) or ":" not in factory
    ):
        raise ValueError(f"[plugins.{category}].factory must use module:callable syntax")


def _positive_integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"[detector].{name} must be a positive integer")
    return value
