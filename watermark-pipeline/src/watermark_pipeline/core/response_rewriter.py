"""Small OpenAI-compatible chat client for prompt-based response rewriting."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .config import load_config
from .runtime_config import build_chat_completion_payload


def load_rewriter_profile(path: Path) -> dict[str, Any]:
    profile = load_config(path.expanduser().resolve()).get("rewriter")
    if not isinstance(profile, Mapping):
        raise ValueError("rewriter profile must contain a [rewriter] table")
    return dict(profile)


class OpenAICompatibleRewriter:
    def __init__(
        self,
        config: Mapping[str, Any],
        on_request: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.base_url = _required_text(config, "base_url").rstrip("/")
        self.model = _required_text(config, "model")
        self.on_request = on_request
        api_key_env = config.get("api_key_env")
        if api_key_env is not None:
            if not isinstance(api_key_env, str) or not api_key_env.strip():
                raise ValueError("rewriter.api_key_env must be a non-empty environment variable name")
            self.api_key = os.environ.get(api_key_env.strip(), "")
            if not self.api_key:
                raise ValueError(
                    f"rewriter.api_key_env names an unset variable: {api_key_env.strip()}"
                )
        else:
            self.api_key = config.get("api_key", "")
            if not isinstance(self.api_key, str):
                raise ValueError("rewriter.api_key must be text")
        self.timeout_seconds = _positive_number(
            config.get("timeout_seconds", 120), "timeout_seconds"
        )
        self.max_tokens = _positive_integer(config.get("max_tokens", 512), "max_tokens")
        request_options = config.get("request_options", {})
        if not isinstance(request_options, Mapping):
            raise ValueError("rewriter.request_options must be a table")
        reserved = {"model", "messages", "temperature", "max_tokens", "stream", "api_key", "authorization"}
        overlapping = reserved.intersection(request_options)
        if overlapping:
            raise ValueError(f"rewriter.request_options cannot set {', '.join(sorted(overlapping))}")
        self.request_options = dict(request_options)
        self.temperature = config.get("temperature", 0.7)
        if (
            isinstance(self.temperature, bool)
            or not isinstance(self.temperature, (int, float))
            or not 0 <= float(self.temperature) <= 2
        ):
            raise ValueError("rewriter.temperature must be in [0, 2]")

    def rewrite(
        self,
        query: str,
        response: str,
        observed_signs: str,
        target_signs: str,
        attempt: int,
    ) -> str:
        candidates = self.rewrite_candidates(
            query=query,
            response=response,
            sentence=response,
            previous_sentence="",
            next_sentence="",
            plane_feedback=[],
            target_signs=target_signs,
            attempt=attempt,
            candidate_count=1,
        )
        return candidates[0]

    def rewrite_candidates(
        self,
        *,
        query: str,
        response: str,
        sentence: str,
        previous_sentence: str,
        next_sentence: str,
        plane_feedback: list[Mapping[str, Any]],
        target_signs: str,
        attempt: int,
        candidate_count: int,
    ) -> list[str]:
        if isinstance(candidate_count, bool) or not isinstance(candidate_count, int) or candidate_count < 1:
            raise ValueError("candidate_count must be a positive integer")
        system_prompt = (
            "Rewrite only the selected sentence. Each candidate must stand on its "
            "own in the same context. Preserve every fact, qualification, technical "
            "detail, and task outcome, including names, numbers, commands, test "
            "results, and uncertainty. Do not add claims or edit neighboring sentences.\n\n"
            "Explore widely in a single batch. Make each candidate markedly different "
            "in wording and structure both from the original and from the other "
            "candidates. Try different clause orders, grammatical subjects, voices, "
            "or openings. Where the original supports it, lead with the outcome, "
            "the action, or the verification. Avoid clusters of nearly identical "
            "synonym substitutions. Seek large changes in expression while keeping "
            "the meaning intact.\n\n"
            "Use plane_feedback as a search hint. Each sentence_target_projection "
            "is already oriented toward the target. A larger sentence_shortfall "
            "marks a direction where the current wording needs more movement. "
            "Propose varied phrasings and let the downstream scorer measure their "
            "actual effect. Keep each candidate natural and about the same length "
            "as the original. Do not add padding or mention the watermark, planes, "
            "scores, or embeddings in any candidate. Return "
            f"only a compact JSON array containing exactly {candidate_count} sentence "
            "strings; do not add markdown or explanations."
        )
        user_payload = {
            "problem": query,
            "response_context": response,
            "previous_sentence": previous_sentence,
            "selected_sentence": sentence,
            "next_sentence": next_sentence,
            "plane_feedback": plane_feedback,
            "target_signs": target_signs,
            "rewrite_round": attempt,
            "candidate_count": candidate_count,
        }
        payload = self.complete(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
            ]
        )
        candidates = _completion_candidates(payload, candidate_count)
        if not candidates:
            raise RuntimeError("response rewriter returned no sentence candidates")
        return candidates

    def complete(self, messages: list[dict[str, str]]) -> Mapping[str, Any]:
        payload = build_chat_completion_payload(
            endpoint=self.base_url,
            model=self.model,
            messages=messages,
            temperature=float(self.temperature),
            max_tokens=self.max_tokens,
        )
        payload.update(self.request_options)
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        url = self.base_url
        if not url.endswith("/chat/completions"):
            url += "/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = Request(url, data=body, headers=headers, method="POST")
        started = time.monotonic()
        event: dict[str, Any] = {"model": self.model, "started_at": datetime.now(timezone.utc).isoformat()}
        try:
            with urlopen(request, timeout=float(self.timeout_seconds)) as response_stream:
                event["http_status"] = response_stream.status
                payload = json.loads(response_stream.read().decode("utf-8"))
                if not isinstance(payload, Mapping):
                    raise RuntimeError("model endpoint returned a non-object response")
                event.update(usage=payload.get("usage"), response_model=payload.get("model"), request_id=payload.get("id"))
                return payload
        except (HTTPError, URLError, TimeoutError, OSError, json.JSONDecodeError) as error:
            if isinstance(error, HTTPError):
                event["http_status"] = error.code
            event["error"] = type(error).__name__
            raise RuntimeError(f"response rewrite request failed: {error}") from error
        finally:
            if self.on_request is not None:
                event["elapsed_seconds"] = time.monotonic() - started
                self.on_request(event)


def _completion_candidates(payload: Any, limit: int) -> list[str]:
    if not isinstance(payload, Mapping):
        raise RuntimeError("response rewriter returned a non-object payload")
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise RuntimeError("response rewriter returned no choices")
    candidates: list[str] = []
    for choice in choices:
        if not isinstance(choice, Mapping):
            continue
        message = choice.get("message")
        content = message.get("content") if isinstance(message, Mapping) else None
        text = _content_text(content)
        if text is None:
            continue
        candidates.extend(_parse_candidate_array(text))
        if len(candidates) >= limit:
            break
    unique: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        cleaned = candidate.strip()
        if cleaned and cleaned not in seen:
            unique.append(cleaned)
            seen.add(cleaned)
        if len(unique) >= limit:
            break
    return unique


def _content_text(content: Any) -> str | None:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        pieces = [
            item["text"]
            for item in content
            if isinstance(item, Mapping) and isinstance(item.get("text"), str)
        ]
        return "".join(pieces) if pieces else None
    return None


def _parse_candidate_array(text: str) -> list[str]:
    content = text.strip()
    if content.startswith("```"):
        content = content.strip("`").removeprefix("json").strip()
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        if content.startswith("["):
            return _parse_complete_array_prefix(content)
        return [content] if content else []
    if isinstance(parsed, list):
        return [item for item in parsed if isinstance(item, str)]
    if isinstance(parsed, Mapping):
        values = parsed.get("candidates")
        if isinstance(values, list):
            return [item for item in values if isinstance(item, str)]
    return []


def _parse_complete_array_prefix(content: str) -> list[str]:
    """Recover complete strings when a JSON candidate array is token-truncated."""
    decoder = json.JSONDecoder()
    index = 1
    candidates: list[str] = []
    while index < len(content):
        while index < len(content) and (content[index].isspace() or content[index] == ","):
            index += 1
        if index >= len(content) or content[index] == "]":
            break
        try:
            value, end = decoder.raw_decode(content, index)
        except json.JSONDecodeError:
            break
        if isinstance(value, str):
            candidates.append(value)
        index = end
    return candidates


def _required_text(config: Mapping[str, Any], name: str) -> str:
    value = config.get(name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"rewriter.{name} must be non-empty text")
    return value.strip()


def _positive_integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"rewriter.{name} must be a positive integer")
    return value


def _positive_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"rewriter.{name} must be a positive number")
    result = float(value)
    if result <= 0:
        raise ValueError(f"rewriter.{name} must be a positive number")
    return result
