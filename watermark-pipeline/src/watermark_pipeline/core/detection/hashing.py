"""Versioned hash framing and secret lookup for the detector."""

from __future__ import annotations

import hashlib
import os
import re

from ..contracts import DetectionParameters


_SAFE_ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_HASH_FORMAT = b"watermark-pipeline\x00sha256-framed-v1\x00"


def resolve_key(params: DetectionParameters, role: str) -> bytes:
    """Resolve a named key role through its environment-variable reference."""
    env_name = params.key_refs.get(role)
    if not isinstance(env_name, str) or not _SAFE_ENV_NAME.fullmatch(env_name):
        raise ValueError(
            f"DetectionParameters.key_refs[{role!r}] must name an environment variable"
        )
    value = os.environ.get(env_name)
    if value is None or not value.strip():
        raise ValueError(
            f"watermark key environment variable {env_name!r} is unset or empty"
        )
    return value.encode("utf-8")


def hash_to_int(domain: str, *parts: bytes) -> int:
    """Hash framed byte components with SHA-256 and return the unsigned integer.

    Eight-byte length prefixes prevent component-boundary ambiguity. The domain
    string separates bit selection, bit encoding, and final predicate hashes.
    """
    if not isinstance(domain, str) or not domain:
        raise ValueError("hash domain must be a non-empty string")
    if not parts:
        raise ValueError("at least one hash component is required")
    components = (domain.encode("utf-8"), *parts)
    digest = hashlib.sha256()
    digest.update(_HASH_FORMAT)
    for component in components:
        if not isinstance(component, bytes):
            raise TypeError("hash components must be bytes")
        digest.update(len(component).to_bytes(8, byteorder="big", signed=False))
        digest.update(component)
    return int.from_bytes(digest.digest(), byteorder="big", signed=False)
