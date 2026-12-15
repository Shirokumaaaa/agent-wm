from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from response_harness import (  # noqa: E402
    build_finalization_messages,
    extract_detection_response,
    generate_final_response,
)


def test_detection_prefers_harness_final_response():
    selected = extract_detection_response(
        final_response="The parser fix was verified with a reproduction script.",
        trajectory=[{"thought": "Last intermediate thought"}],
    )
    assert selected == {
        "response": "The parser fix was verified with a reproduction script.",
        "source": "harness_final_response",
    }


def test_detection_fallback_is_detection_side_only():
    trajectory = [
        {"thought": "Now run the next test:", "response": ""},
        {"thought": "Exit due to cost limit", "response": "Exit due to cost limit"},
    ]
    selected = extract_detection_response(
        final_response="",
        trajectory=trajectory,
        allow_fallback=True,
    )
    assert selected == {
        "response": "Now run the next test:",
        "source": "detector_fallback_last_thought",
        "step_index": 0,
    }


def test_detection_can_disable_fallback():
    selected = extract_detection_response(
        final_response="",
        trajectory=[{"thought": "Last intermediate thought"}],
        allow_fallback=False,
    )
    assert selected == {"response": "", "source": "missing"}


def test_finalizer_does_not_fallback_when_api_key_is_missing(monkeypatch):
    monkeypatch.delenv("MISSING_API_KEY", raising=False)
    result = generate_final_response(
        endpoint="https://example.invalid/chat/completions",
        model="test-model",
        api_key_env="MISSING_API_KEY",
        problem_statement="Fix a parser bug.",
        trajectory=[{"thought": "Intermediate thought", "action": "ls", "observation": ""}],
        patch="diff --git a/a.py b/a.py",
        exit_status="exit_cost",
    )
    assert result["status"] == "api_key_missing"
    assert result["response"] == ""


def test_finalization_prompt_contains_execution_evidence_without_ground_truth():
    messages = build_finalization_messages(
        problem_statement="The parser fails on empty keys.",
        trajectory=[
            {
                "thought": "Let me inspect the parser.",
                "action": "sed -n '1,20p' parser.py",
                "observation": "def parse(...):",
            }
        ],
        patch="diff --git a/parser.py b/parser.py",
        exit_status="submitted",
    )
    rendered = "\n".join(message["content"] for message in messages)
    assert "The parser fails on empty keys." in rendered
    assert "diff --git a/parser.py b/parser.py" in rendered
    assert "Let me inspect the parser." in rendered
    assert "Here is a summary of the work on this task." not in rendered


def test_finalizer_omits_tool_choice_when_no_tools_are_sent(monkeypatch):
    captured = []

    class DummyResponse:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self):
            return json.dumps(
                {
                    "model": "test-model",
                    "choices": [
                        {
                            "message": {"content": "The fix is complete."},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 4},
                }
            ).encode("utf-8")

    def fake_urlopen(request, timeout):
        captured.append(json.loads(request.data))
        return DummyResponse()

    monkeypatch.setenv("TEST_FINALIZER_KEY", "test-secret")
    monkeypatch.setattr("response_harness.urllib.request.urlopen", fake_urlopen)
    result = generate_final_response(
        endpoint="https://example.invalid/v1/chat/completions",
        model="test-model",
        api_key_env="TEST_FINALIZER_KEY",
        problem_statement="Fix a parser bug.",
        trajectory=[{"thought": "Intermediate thought", "action": "ls", "observation": ""}],
        patch="diff --git a/a.py b/a.py",
        exit_status="submitted",
    )

    assert result["status"] == "ok"
    assert result["response"] == "The fix is complete."
    assert "tool_choice" not in captured[0]
    assert "tools" not in captured[0]
