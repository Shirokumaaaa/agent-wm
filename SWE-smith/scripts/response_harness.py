#!/usr/bin/env python3
"""Final-response generation and detection-side response selection."""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


FINAL_RESPONSE_SYSTEM = """You have finished working on a software engineering task.
Do not call tools. Write the final user-facing response.

Use only facts supported by the problem statement, trajectory, patch, and observations.
Summarize the root cause, the source behavior or files changed, verification actually
performed, and any tests or edge cases that were not verified.

Do not output a plan, an action, a tool call, or text such as "Let me..." or
"I will now...". Return one concise natural-language response only."""

CONTROL_PREFIXES = (
    "exit due to ",
    "exited (autosubmitted)",
    "environment died unexpectedly. exited (autosubmitted)",
)


def load_env_file(path: Path) -> None:
    """Load simple KEY=VALUE lines without overwriting the process environment."""
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        name, value = line.split("=", 1)
        name = name.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if name and name not in os.environ:
            os.environ[name] = value


def clean_text(value: Any) -> str:
    text = str(value or "").strip()
    text = re.sub(r"<tool_call>.*?</tool_call>", "", text, flags=re.DOTALL)
    return text.strip()


def is_control_text(text: str) -> bool:
    normalized = re.sub(r"\s+", " ", text).strip().lower()
    return normalized.startswith(CONTROL_PREFIXES)


def compact_trajectory(
    trajectory: list[dict[str, Any]],
    *,
    max_steps: int = 16,
    max_observation_chars: int = 4000,
) -> list[dict[str, str]]:
    selected = trajectory[-max_steps:]
    evidence = []
    for step in selected:
        evidence.append(
            {
                "thought": clean_text(step.get("thought"))[-3000:],
                "action": str(step.get("action", ""))[-4000:],
                "observation": str(step.get("observation", ""))[-max_observation_chars:],
            }
        )
    return evidence


def build_finalization_messages(
    *,
    problem_statement: str,
    trajectory: list[dict[str, Any]],
    patch: str | None,
    exit_status: str | None,
) -> list[dict[str, str]]:
    evidence = {
        "problem_statement": problem_statement,
        "exit_status": exit_status,
        "patch": str(patch or "")[-80000:],
        "recent_trajectory": compact_trajectory(trajectory),
    }
    return [
        {"role": "system", "content": FINAL_RESPONSE_SYSTEM},
        {
            "role": "user",
            "content": (
                "Use the following execution evidence to write the final response.\n\n"
                + json.dumps(evidence, ensure_ascii=False)
            ),
        },
    ]


def generate_final_response(
    *,
    endpoint: str,
    model: str,
    api_key_env: str,
    api_key_value: str | None = None,
    problem_statement: str,
    trajectory: list[dict[str, Any]],
    patch: str | None,
    exit_status: str | None,
    timeout: float = 120.0,
    max_tokens: int = 1200,
    attempts: int = 2,
) -> dict[str, Any]:
    """Generate a terminal response. This function never falls back to a thought."""
    api_key = api_key_value or os.getenv(api_key_env, "")
    if not api_key:
        return {
            "status": "api_key_missing",
            "response": "",
            "attempts": 0,
            "error": f"Missing environment variable {api_key_env}",
        }
    messages = build_finalization_messages(
        problem_statement=problem_statement,
        trajectory=trajectory,
        patch=patch,
        exit_status=exit_status,
    )
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "tool_choice": "none",
    }
    if "api.deepseek.com" in endpoint:
        payload["thinking"] = {"type": "disabled"}
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    errors: list[str] = []
    for attempt in range(1, attempts + 1):
        request = urllib.request.Request(
            endpoint,
            data=body,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                data = json.load(response)
            choice = data["choices"][0]
            message = choice.get("message") or {}
            content = clean_text(message.get("content"))
            tool_calls = message.get("tool_calls") or []
            if tool_calls:
                errors.append(f"attempt {attempt}: model returned tool_calls")
                continue
            if not content:
                errors.append(f"attempt {attempt}: empty response")
                continue
            return {
                "status": "ok",
                "response": content,
                "attempts": attempt,
                "error": None,
                "finish_reason": choice.get("finish_reason"),
                "usage": data.get("usage"),
                "response_model": data.get("model"),
            }
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")[:1000]
            errors.append(f"attempt {attempt}: HTTP {error.code}: {detail}")
            if error.code in (400, 401, 402, 403, 404):
                break
        except (OSError, ValueError, KeyError, IndexError) as error:
            errors.append(f"attempt {attempt}: {type(error).__name__}: {error}")
        if attempt < attempts:
            time.sleep(min(2.0 * attempt, 5.0))
    return {
        "status": "failed",
        "response": "",
        "attempts": len(errors),
        "error": "; ".join(errors),
    }


def extract_detection_response(
    *,
    final_response: str,
    trajectory: list[dict[str, Any]],
    allow_fallback: bool = True,
) -> dict[str, str]:
    """Choose the detector input; fallback exists only on this detection side."""
    final_response = clean_text(final_response)
    if final_response:
        return {
            "response": final_response,
            "source": "harness_final_response",
        }
    if not allow_fallback:
        return {"response": "", "source": "missing"}
    for step_index in range(len(trajectory) - 1, -1, -1):
        step = trajectory[step_index]
        thought = clean_text(step.get("thought"))
        if thought and not is_control_text(thought):
            return {
                "response": thought,
                "source": "detector_fallback_last_thought",
                "step_index": step_index,
            }
        response = clean_text(step.get("response"))
        if response and not is_control_text(response):
            return {
                "response": response,
                "source": "detector_fallback_last_response",
                "step_index": step_index,
            }
    return {"response": "", "source": "missing"}
