"""Repository-wide environment loading and relative-path helpers."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[4]
_EXPANSION = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
FINAL_RESPONSE_INSTRUCTION = """The execution phase for this task is over.

Do not call tools and do not act on the environment. Using the complete problem,
trajectory, tool observations, patch-related edits, and checks already shown above,
write the final user-facing response.

Summarize the root cause, the behavior or files changed, verification actually run,
and any tests or limitations that remain unverified. Use only evidence present in
the supplied context. Return one natural-language response only. Do not start with
a plan or text such as "Let me", "I will now", or "Next I". """


def _parse_env_value(raw: str) -> str:
    value = raw.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return value[1:-1]
    if " #" in value and not value.startswith(("'", '"')):
        return value.split(" #", 1)[0].rstrip()
    return value


def _expand(value: str, known: Mapping[str, str]) -> str:
    for _ in range(10):
        expanded = _EXPANSION.sub(
            lambda match: str(known.get(match.group(1), match.group(0))),
            value,
        )
        if expanded == value:
            return expanded
        value = expanded
    raise ValueError(f"environment value has cyclic or excessive variable expansion: {value!r}")


def load_repo_env(
    path: str | Path | None = None,
    *,
    override: bool = False,
) -> Path:
    """Load a KEY=VALUE file and resolve its path relative to the repository root."""
    raw_path = path or os.environ.get("AGENT_WM_ENV_FILE") or ".env"
    env_path = Path(raw_path).expanduser()
    if not env_path.is_absolute():
        env_path = REPO_ROOT / env_path
    env_path = env_path.resolve()
    if not env_path.is_file():
        raise FileNotFoundError(f"configuration file not found: {env_path}")

    values: dict[str, str] = {}
    for line_number, raw_line in enumerate(
        env_path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line.removeprefix("export ").strip()
        if "=" not in line:
            raise ValueError(f"{env_path}:{line_number}: expected KEY=VALUE")
        name, raw_value = line.split("=", 1)
        name = name.strip()
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            raise ValueError(f"{env_path}:{line_number}: invalid environment name {name!r}")
        value = _parse_env_value(raw_value)
        known = {**values, **os.environ}
        values[name] = _expand(value, known)

    for name, value in values.items():
        if override or name not in os.environ:
            os.environ[name] = value
    return env_path


def require_env(name: str) -> str:
    value = os.environ.get(name)
    if value is None or not value.strip():
        raise ValueError(f"required environment variable is unset or empty: {name}")
    return value


def env_text(name: str, default: str | None = None) -> str:
    if name in os.environ:
        value = os.environ[name]
        if value.strip():
            return value
    if default is not None:
        return default
    return require_env(name)


def env_int(name: str, default: int | None = None) -> int:
    raw = env_text(name) if default is None else os.environ.get(name, str(default))
    try:
        return int(raw)
    except ValueError as error:
        raise ValueError(f"environment variable {name} must be an integer, got {raw!r}") from error


def env_float(name: str, default: float | None = None) -> float:
    raw = env_text(name) if default is None else os.environ.get(name, str(default))
    try:
        return float(raw)
    except ValueError as error:
        raise ValueError(f"environment variable {name} must be a number, got {raw!r}") from error


def env_bool(name: str, default: bool | None = None) -> bool:
    raw = (
        env_text(name)
        if default is None
        else os.environ.get(name, "true" if default else "false")
    ).strip().lower()
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"environment variable {name} must be a boolean, got {raw!r}")


def env_relpath(name: str) -> Path:
    raw = require_env(name)
    path = Path(raw).expanduser()
    if path.is_absolute():
        raise ValueError(
            f"environment variable {name} must be repository-relative, got {raw!r}"
        )
    return (REPO_ROOT / path).resolve()


def resolve_repo_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (REPO_ROOT / path).resolve()


def build_chat_completion_payload(
    *,
    endpoint: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int,
    tools: list[dict[str, Any]] | None = None,
    tool_choice: str | dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a provider-safe text-only or tool-enabled chat payload."""
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if tools:
        payload["tools"] = tools
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
    elif tool_choice not in {None, "none"}:
        raise ValueError("tool_choice requires a non-empty tools list")
    if "api.deepseek.com" in endpoint:
        payload["thinking"] = {"type": "disabled"}
    return payload
