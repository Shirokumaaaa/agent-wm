#!/usr/bin/env python3
"""Render a LLaMA-Factory YAML from repository .env paths and settings."""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[2]
WATERMARK_SRC = ROOT / "watermark-pipeline/src"
if str(WATERMARK_SRC) not in sys.path:
    sys.path.insert(0, str(WATERMARK_SRC))

from watermark_pipeline.core.runtime_config import (  # noqa: E402
    env_relpath,
    load_repo_env,
    resolve_repo_path,
)


_ENV_REFERENCE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
PATH_ENVIRONMENT = {
    "model_name_or_path": "SWEGYM_MODEL_DIR",
    "dataset_dir": "SWEGYM_SFT_DATASET_DIR",
    "output_dir": "SWEGYM_TRAIN_OUTPUT_DIR",
    "resume_from_checkpoint": "SWEGYM_TRAIN_RESUME_FROM_CHECKPOINT",
}
OPTIONAL_PATH_ENVIRONMENT = {
    "adapter_name_or_path": "SWEGYM_TRAIN_ADAPTER_DIR",
}


def _expand(value: Any) -> Any:
    if isinstance(value, str):
        def replace(match: re.Match[str]) -> str:
            name = match.group(1)
            replacement = os.environ.get(name)
            if replacement is None:
                raise ValueError(f"training config references unset environment variable {name}")
            return replacement

        return _ENV_REFERENCE.sub(replace, value)
    if isinstance(value, list):
        return [_expand(item) for item in value]
    if isinstance(value, dict):
        return {key: _expand(item) for key, item in value.items()}
    return value


def render(config_path: Path, output_path: Path) -> Path:
    document = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError("LLaMA-Factory config must be a YAML mapping")
    document = _expand(document)
    for field, name in PATH_ENVIRONMENT.items():
        value = os.environ.get(name, "")
        if value.strip():
            document[field] = str(env_relpath(name))
        elif field == "resume_from_checkpoint":
            document.pop(field, None)
    for field, name in OPTIONAL_PATH_ENVIRONMENT.items():
        if os.environ.get(name, "").strip():
            document[field] = str(env_relpath(name))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        yaml.safe_dump(document, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return output_path


def main() -> int:
    load_repo_env()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config_path = (
        resolve_repo_path(args.input)
        if args.input is not None
        else env_relpath("SWEGYM_TRAIN_CONFIG")
    )
    output_path = (
        resolve_repo_path(args.output)
        if args.output is not None
        else env_relpath("SWEGYM_TRAIN_PREPARED_CONFIG")
    )
    print(render(config_path, output_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
