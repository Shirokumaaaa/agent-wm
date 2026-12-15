from __future__ import annotations

from pathlib import Path
import json

import pytest

from watermark_pipeline.core.semantic_pipeline import _load_semantic_config
from watermark_pipeline.core.response_rewriter import OpenAICompatibleRewriter
from watermark_pipeline.core.runtime_config import (
    REPO_ROOT,
    build_chat_completion_payload,
    env_relpath,
    load_repo_env,
)


def test_env_file_expansion_and_relative_paths(tmp_path, monkeypatch):
    env_file = tmp_path / "runtime.env"
    env_file.write_text(
        "TEST_BASE=artifacts/example\n"
        "TEST_FILE=${TEST_BASE}/data.jsonl\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("TEST_BASE", raising=False)
    monkeypatch.delenv("TEST_FILE", raising=False)
    load_repo_env(env_file)
    assert env_relpath("TEST_FILE") == (REPO_ROOT / "artifacts/example/data.jsonl").resolve()


def test_text_payload_omits_tool_choice_without_tools():
    payload = build_chat_completion_payload(
        endpoint="https://api.openai.com/v1/chat/completions",
        model="gpt-4.1-mini",
        messages=[{"role": "user", "content": "Return a final response."}],
        temperature=0.0,
        max_tokens=32,
    )
    assert "tools" not in payload
    assert "tool_choice" not in payload


def test_tool_payload_only_sends_tool_choice_when_tools_exist():
    tools = [{"type": "function", "function": {"name": "bash", "parameters": {}}}]
    payload = build_chat_completion_payload(
        endpoint="https://api.deepseek.com/chat/completions",
        model="deepseek-flash",
        messages=[{"role": "user", "content": "Run a command."}],
        temperature=0.0,
        max_tokens=32,
        tools=tools,
        tool_choice="auto",
    )
    assert payload["tools"] == tools
    assert payload["tool_choice"] == "auto"
    assert payload["thinking"] == {"type": "disabled"}


def test_tool_choice_without_tools_is_rejected():
    with pytest.raises(ValueError, match="requires a non-empty tools list"):
        build_chat_completion_payload(
            endpoint="https://api.openai.com/v1/chat/completions",
            model="gpt-4.1-mini",
            messages=[],
            temperature=0.0,
            max_tokens=1,
            tool_choice="auto",
        )


def test_semantic_config_is_overridden_by_environment(tmp_path, monkeypatch):
    config = tmp_path / "semantic.toml"
    config.write_text(
        "[semantic_hyperplane]\n"
        "[semantic_hyperplane.rewriter]\n",
        encoding="utf-8",
    )
    env_file = tmp_path / "test.env"
    env_file.write_text("# isolated test environment\n", encoding="utf-8")
    monkeypatch.setenv("AGENT_WM_ENV_FILE", str(env_file))
    values = {
        "WATERMARK_MESSAGE": "0101010101010101",
        "WATERMARK_BIT_LENGTH": "16",
        "WATERMARK_CODE_MODULUS": "256",
        "WATERMARK_TARGET_SIGNS": "+-",
        "WATERMARK_MIN_MARGIN": "0.02",
        "WATERMARK_EMBEDDING_MODEL": "BAAI/bge-small-en-v1.5",
        "WATERMARK_DEVICE": "cpu",
        "WATERMARK_REJECT_OVERLONG_RESPONSE_SPANS": "false",
        "WATERMARK_ID_FIELD": "record_id",
        "WATERMARK_QUERY_FIELD": "problem_statement",
        "WATERMARK_RESPONSE_FIELD": "response",
        "WATERMARK_INPUT_FILE": "artifacts/test/input.jsonl",
        "WATERMARK_OUTPUT_FILE": "artifacts/test/output.jsonl",
        "WATERMARK_REPORT_DIR": "artifacts/test/report",
        "WATERMARK_KEY_SECRET": "a" * 64,
        "WATERMARK_KEY_QUERY": "b" * 64,
        "WATERMARK_KEY_RESPONSE": "c" * 64,
        "WATERMARK_REWRITER_ENABLED": "false",
        "WATERMARK_MAX_ROUNDS": "4",
        "WATERMARK_TOP_K_SENTENCES": "1",
        "WATERMARK_CANDIDATES_PER_SENTENCE": "2",
    }
    for name, value in values.items():
        monkeypatch.setenv(name, value)

    _, section, _ = _load_semantic_config(config, mode="watermark")
    assert section["watermark_message"] == "0101010101010101"
    assert section["target_signs"] == "+-"
    assert section["key_secret"] == "a" * 64

    monkeypatch.setenv("WATERMARK_BIT_LENGTH", "8")
    with pytest.raises(ValueError, match="WATERMARK_MESSAGE length"):
        _load_semantic_config(config, mode="watermark")


def test_deepseek_rewriter_disables_thinking(monkeypatch):
    captured = {}

    class FakeResponse:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps(
                {
                    "choices": [{"message": {"content": "OK"}}],
                    "usage": {},
                }
            ).encode("utf-8")

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["payload"] = json.loads(request.data.decode("utf-8"))
        return FakeResponse()

    monkeypatch.setenv("TEST_DEEPSEEK_KEY", "test-key")
    monkeypatch.setattr(
        "watermark_pipeline.core.response_rewriter.urlopen",
        fake_urlopen,
    )
    client = OpenAICompatibleRewriter(
        {
            "base_url": "https://api.deepseek.com",
            "model": "deepseek-flash",
            "api_key_env": "TEST_DEEPSEEK_KEY",
            "temperature": 0.2,
            "max_tokens": 64,
        }
    )
    payload = client.complete([{"role": "user", "content": "Reply OK."}])
    assert payload["choices"][0]["message"]["content"] == "OK"
    assert captured["url"] == "https://api.deepseek.com/chat/completions"
    assert captured["payload"]["thinking"] == {"type": "disabled"}
