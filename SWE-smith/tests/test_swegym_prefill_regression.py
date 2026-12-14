from __future__ import annotations

import sys
from pathlib import Path

import pytest


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from swegym_prefill_regression import (  # noqa: E402
    FINAL_INSTRUCTION,
    build_prefill_messages,
    validate_candidate,
)


def candidate() -> dict:
    messages = [
        {"role": "system", "content": "system"},
        {"role": "assistant", "content": "<function=execute_bash></function>"},
        {"role": "user", "content": "EXECUTION RESULT"},
        {"role": "assistant", "content": "The final response."},
        {"role": "user", "content": "Please continue."},
        {"role": "assistant", "content": "<function=finish></function>"},
    ]
    return {
        "record_id": "record-1",
        "messages": messages,
        "response_span": {"message_index": 3, "start": 0, "end": 19},
        "response": "The final response.",
    }


def test_prefill_stops_before_target_response_and_excludes_future_turns():
    row = candidate()
    validate_candidate(row, 1)
    messages = build_prefill_messages(row)
    assert [message["content"] for message in messages[:-1]] == [
        "system",
        "<function=execute_bash></function>",
        "EXECUTION RESULT",
    ]
    assert messages[-1] == {"role": "user", "content": FINAL_INSTRUCTION}
    assert "The final response." not in str(messages)
    assert "Please continue." not in str(messages)


def test_invalid_target_position_is_rejected():
    row = candidate()
    row["response_span"]["message_index"] = 0
    with pytest.raises(ValueError, match="invalid response span"):
        validate_candidate(row, 1)
