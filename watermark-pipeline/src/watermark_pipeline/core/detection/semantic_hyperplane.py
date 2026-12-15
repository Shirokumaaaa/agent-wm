"""Deterministic semantic-hyperplane watermark primitives."""

from __future__ import annotations

import hashlib
import hmac
import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .hashing import hash_to_int


EMBEDDING_DIMENSION = 384


@dataclass(frozen=True)
class HyperplaneEvaluation:
    selected_index: int
    encoded_code: int
    signs: str
    target_signs: str
    projections: tuple[float, ...]
    margins: tuple[float, ...]
    hit: bool
    margin_satisfied: bool | None
    target_margins: tuple[float, ...] = ()
    sentence_projections: tuple[tuple[float, ...], ...] = ()


def encode_watermark_bits(
    message: str,
    key_secret: str,
    modulus: int,
) -> list[int]:
    """Map every bit position to its SHA-256-derived secret integer."""
    _validate_message(message)
    _validate_key(key_secret, "key_secret")
    _positive_integer(modulus, "code_modulus")
    secret = key_secret.encode("utf-8")
    return [
        hash_to_int(
            "encode-bit-v1",
            message[index].encode("ascii"),
            secret,
            str(index).encode("ascii"),
        )
        % modulus
        for index in range(len(message))
    ]


def serialize_query_embedding(vector: Sequence[float] | np.ndarray) -> bytes:
    """Serialize a normalized 384-vector as C-order little-endian float32."""
    values = np.asarray(vector, dtype=np.float32)
    if values.shape != (EMBEDDING_DIMENSION,):
        raise ValueError(
            f"query embedding must have shape ({EMBEDDING_DIMENSION},)"
        )
    if not np.isfinite(values).all():
        raise ValueError("query embedding contains non-finite values")
    return np.ascontiguousarray(values.astype("<f4", copy=False)).tobytes(order="C")


def select_bit_index(
    query_embedding: Sequence[float] | np.ndarray,
    key_query: str,
    message_length: int,
) -> int:
    """Select the watermark position using HMAC-SHA256 over query bytes."""
    _validate_key(key_query, "key_query")
    _positive_integer(message_length, "message_length")
    query_bytes = serialize_query_embedding(query_embedding)
    digest = hmac.new(
        key_query.encode("utf-8"), query_bytes, hashlib.sha256
    ).digest()
    return int.from_bytes(digest, byteorder="big", signed=False) % message_length


def derive_plane_seed(
    encoded_code: int,
    plane_index: int,
    key_response: str,
    code_modulus: int,
    salt: int | None = None,
) -> int:
    """Derive an integer NumPy seed from the code and one-byte plane index."""
    _validate_key(key_response, "key_response")
    _positive_integer(code_modulus, "code_modulus")
    if (
        isinstance(encoded_code, bool)
        or not isinstance(encoded_code, int)
        or not 0 <= encoded_code < code_modulus
    ):
        raise ValueError("encoded_code must be in [0, code_modulus)")
    if isinstance(plane_index, bool) or not isinstance(plane_index, int):
        raise ValueError("plane_index must be an integer")
    if not 0 <= plane_index <= 255:
        raise ValueError("plane_index must fit in one byte")

    code_width = max(1, ((code_modulus - 1).bit_length() + 7) // 8)
    message = encoded_code.to_bytes(code_width, byteorder="big", signed=False)
    message += plane_index.to_bytes(1, byteorder="big", signed=False)
    if salt is not None:
        if isinstance(salt, bool) or not isinstance(salt, int) or not 0 <= salt < 2**64:
            raise ValueError("salt must be an integer in [0, 2**64) or None")
        message += salt.to_bytes(8, byteorder="big", signed=False)
    digest = hmac.new(
        key_response.encode("utf-8"), message, hashlib.sha256
    ).digest()
    return int.from_bytes(digest, byteorder="big", signed=False)


def derive_plane_normals(
    encoded_code: int,
    key_response: str,
    code_modulus: int,
    *,
    plane_count: int,
    dimension: int = EMBEDDING_DIMENSION,
    salt: int | None = None,
) -> np.ndarray:
    """Generate unit Gaussian normals with deterministic PCG64 seeds."""
    if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension < 1:
        raise ValueError("dimension must be a positive integer")
    if (
        isinstance(plane_count, bool)
        or not isinstance(plane_count, int)
        or not 1 <= plane_count <= 256
    ):
        raise ValueError("plane_count must be an integer in [1, 256]")
    normals: list[np.ndarray] = []
    for plane_index in range(plane_count):
        seed = derive_plane_seed(
            encoded_code,
            plane_index,
            key_response,
            code_modulus,
            salt=salt,
        )
        generator = np.random.Generator(np.random.PCG64(seed))
        vector = generator.standard_normal(dimension, dtype=np.float64)
        norm = float(np.linalg.norm(vector))
        if norm == 0:
            raise RuntimeError("GaussianPRG produced a zero vector")
        normals.append(vector / norm)
    return np.stack(normals, axis=0)


def evaluate_response_embedding(
    query_embedding: Sequence[float] | np.ndarray,
    response_embedding: Sequence[float] | np.ndarray,
    message: str,
    key_secret: str,
    key_query: str,
    key_response: str,
    code_modulus: int,
    target_signs: str,
    min_margin: float | None = None,
) -> HyperplaneEvaluation:
    """Compatibility wrapper for evaluating one response embedding."""
    return evaluate_sentence_embeddings(
        query_embedding=query_embedding,
        sentence_embeddings=np.asarray(response_embedding, dtype=np.float64)[None, :],
        message=message,
        key_secret=key_secret,
        key_query=key_query,
        key_response=key_response,
        code_modulus=code_modulus,
        target_signs=target_signs,
        min_margin=min_margin,
    )


def evaluate_sentence_embeddings(
    query_embedding: Sequence[float] | np.ndarray,
    sentence_embeddings: Sequence[Sequence[float]] | np.ndarray,
    message: str,
    key_secret: str,
    key_query: str,
    key_response: str,
    code_modulus: int,
    target_signs: str,
    min_margin: float | None = None,
) -> HyperplaneEvaluation:
    """Evaluate the ordered signs of mean sentence projections."""
    _validate_message(message)
    _validate_signs(target_signs)
    if min_margin is not None:
        if isinstance(min_margin, bool) or not isinstance(min_margin, (int, float)):
            raise ValueError("min_margin must be a non-negative number or omitted")
        if (
            not math.isfinite(float(min_margin))
            or min_margin < 0
            or min_margin > 1
        ):
            raise ValueError("min_margin must be a finite number in [0, 1]")
    codes = encode_watermark_bits(message, key_secret, code_modulus)
    selected_index = select_bit_index(query_embedding, key_query, len(message))
    encoded_code = codes[selected_index]
    normals = derive_plane_normals(
        encoded_code,
        key_response,
        code_modulus,
        plane_count=len(target_signs),
    )

    responses = np.asarray(sentence_embeddings, dtype=np.float64)
    if responses.ndim == 1:
        responses = responses[None, :]
    if (
        responses.ndim != 2
        or responses.shape[0] < 1
        or responses.shape[1] != EMBEDDING_DIMENSION
    ):
        raise ValueError(
            "sentence embeddings must have shape "
            f"(sentence_count, {EMBEDDING_DIMENSION}) with sentence_count >= 1"
        )
    if not np.isfinite(responses).all():
        raise ValueError("sentence embeddings contain non-finite values")
    norms = np.linalg.norm(responses, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("sentence embeddings must not contain a zero vector")
    responses = responses / norms

    sentence_projections_array = responses @ normals.T
    projections = np.mean(sentence_projections_array, axis=0)
    signs = "".join("+" if value > 0 else "-" if value < 0 else "0" for value in projections)
    margins = tuple(float(abs(value)) for value in projections)
    target_margins = tuple(
        float(value * (1.0 if target_sign == "+" else -1.0))
        for value, target_sign in zip(projections, target_signs, strict=True)
    )
    hit = signs == target_signs
    margin_satisfied = (
        None
        if min_margin is None
        else all(value >= float(min_margin) for value in target_margins)
    )
    return HyperplaneEvaluation(
        selected_index=selected_index,
        encoded_code=encoded_code,
        signs=signs,
        target_signs=target_signs,
        projections=tuple(float(value) for value in projections),
        margins=margins,
        hit=hit,
        margin_satisfied=margin_satisfied,
        target_margins=target_margins,
        sentence_projections=tuple(
            tuple(float(value) for value in row)
            for row in sentence_projections_array
        ),
    )


def _validate_message(message: str) -> None:
    if not isinstance(message, str) or not message:
        raise ValueError("watermark_message must be non-empty text")
    if any(bit not in "01" for bit in message):
        raise ValueError("watermark_message must contain only '0' and '1'")


def _validate_key(value: str, name: str) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be non-empty text")


def _validate_signs(value: str) -> None:
    if not isinstance(value, str) or not 1 <= len(value) <= 256:
        raise ValueError("target_signs must contain between 1 and 256 signs")
    if any(sign not in "+-" for sign in value):
        raise ValueError("target_signs may contain only '+' and '-'")


def _positive_integer(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
