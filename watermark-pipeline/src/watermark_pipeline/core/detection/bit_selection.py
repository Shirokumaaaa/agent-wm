"""Select the watermark position from a supplied or resolved problem key."""

from ..contracts import DetectionParameters
from .hashing import hash_to_int, resolve_key


def select_bit(problem_key: str, params: DetectionParameters) -> tuple[int, str]:
    """Return ``(message_index, encoded_code)`` for the canonical problem key."""
    if not isinstance(problem_key, str) or not problem_key.strip():
        raise ValueError("problem_key must be a non-empty canonical string")
    message = params.watermark_message
    if not isinstance(message, str) or not message:
        raise ValueError("watermark_message must not be empty")
    if any(bit not in "01" for bit in message):
        raise ValueError("watermark_message must contain only '0' and '1'")
    if (
        isinstance(params.code_modulus, bool)
        or not isinstance(params.code_modulus, int)
        or params.code_modulus < 1
    ):
        raise ValueError("code_modulus must be a positive integer")

    problem_key_bytes = problem_key.encode("utf-8")
    selection_key = resolve_key(params, "K1")
    selected_index = hash_to_int(
        "select-bit-v1", selection_key, problem_key_bytes
    ) % len(message)

    bit_key = resolve_key(params, "K")
    bit = message[selected_index].encode("ascii")
    index = str(selected_index).encode("ascii")
    encoded = hash_to_int(
        "encode-bit-v1", bit, bit_key, index
    ) % params.code_modulus
    return selected_index, str(encoded)
