"""Prepare an OpenAI-compatible endpoint binding for a downstream harness."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any
from urllib.parse import urlsplit

from ...core.contracts import ModelBinding, PluginDescriptor


_SAFE_ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_SECRET_OPTION_NAMES = {
    "api_key",
    "apikey",
    "api_secret",
    "secret",
    "token",
    "access_token",
    "authorization",
}


class OpenAICompatibleBackend:
    """Map endpoint configuration to the common ``ModelBinding`` contract.

    This adapter does not send requests. The selected harness receives the model
    name, endpoint, credential environment-variable reference, and mapped options.
    """

    descriptor = PluginDescriptor(
        category="model_backend",
        plugin_id="openai-compatible",
        api_version="1.0",
        output_kinds=("model_binding",),
    )

    def prepare(self, config: Mapping[str, Any]) -> ModelBinding:
        name = _required_text(config, "name")
        base_url = _required_text(config, "base_url").rstrip("/")
        _validate_base_url(base_url)

        credential_env = _optional_text(config, "api_key_env")
        if credential_env is not None and not _SAFE_ENV_NAME.fullmatch(credential_env):
            raise ValueError(
                "model backend 'api_key_env' must be an environment variable name, "
                "not a secret value"
            )

        raw_options = config.get("options", {})
        if not isinstance(raw_options, Mapping):
            raise ValueError("model backend 'options' must be a mapping")
        if any(not isinstance(key, str) or not key.strip() for key in raw_options):
            raise ValueError("model backend option names must be non-empty strings")

        secret_options = sorted(
            key for key in raw_options if key.lower().replace("-", "_") in _SECRET_OPTION_NAMES
        )
        if secret_options:
            raise ValueError(
                "model credentials must use 'api_key_env'; secret-like values are "
                f"not accepted in 'options': {secret_options}"
            )
        if any(key.lower() == "name" for key in raw_options):
            raise ValueError(
                "model name is configured with 'name', not inside 'options'"
            )

        options = dict(raw_options)
        options["name"] = name
        return ModelBinding(
            plugin_id=self.descriptor.plugin_id,
            endpoint=base_url,
            credential_env=credential_env,
            options=options,
        )


def _required_text(config: Mapping[str, Any], name: str) -> str:
    value = config.get(name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"model backend requires a non-empty '{name}'")
    return value.strip()


def _optional_text(config: Mapping[str, Any], name: str) -> str | None:
    value = config.get(name)
    if value is None or value == "":
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"model backend '{name}' must be a non-empty string when set")
    return value.strip()


def _validate_base_url(base_url: str) -> None:
    try:
        parsed = urlsplit(base_url)
        valid_authority = bool(parsed.hostname and parsed.port != 0)
    except ValueError as error:
        raise ValueError(f"model backend 'base_url' is invalid: {error}") from error

    if parsed.scheme not in {"http", "https"} or not valid_authority:
        raise ValueError(
            "model backend 'base_url' must be an absolute HTTP(S) URL, "
            "for example 'http://127.0.0.1:8000/v1'"
        )
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError(
            "model backend 'base_url' must not contain credentials, query parameters, "
            "or a fragment; use 'api_key_env' for authentication"
        )


def create(config: Mapping[str, Any]) -> OpenAICompatibleBackend:
    """Plugin factory used by ``PluginRegistry``."""
    del config
    return OpenAICompatibleBackend()
