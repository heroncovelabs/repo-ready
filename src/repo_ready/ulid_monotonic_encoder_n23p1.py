"""Encode/decode 26-character Crockford ULIDs with monotonic increment.

Pure standard library and deterministic: timestamps (milliseconds, 48 bits)
and randomness (80 bits) are always passed in explicitly.
"""

from __future__ import annotations

__all__ = [
    "ALPHABET",
    "MAX_RANDOMNESS",
    "MAX_TIMESTAMP_MS",
    "ULID_LENGTH",
    "decode_ulid",
    "encode_ulid",
    "monotonic_next",
]

ALPHABET = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
ULID_LENGTH = 26
MAX_TIMESTAMP_MS = (1 << 48) - 1
MAX_RANDOMNESS = (1 << 80) - 1
_DECODE = {c: i for i, c in enumerate(ALPHABET)}


def _check_int(value: object, name: str, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0 or value > maximum:
        raise ValueError(f"{name} must be in range 0..{maximum}, got {value}")
    return value


def _encode_int(value: int, length: int) -> str:
    chars = []
    for _ in range(length):
        chars.append(ALPHABET[value & 31])
        value >>= 5
    return "".join(reversed(chars))


def encode_ulid(timestamp_ms: int, randomness: int) -> str:
    """Encode a timestamp (48-bit ms) and randomness (80-bit int) as a ULID."""
    ts = _check_int(timestamp_ms, "timestamp_ms", MAX_TIMESTAMP_MS)
    rnd = _check_int(randomness, "randomness", MAX_RANDOMNESS)
    return _encode_int(ts, 10) + _encode_int(rnd, 16)


def decode_ulid(ulid: str) -> tuple[int, int]:
    """Decode a ULID into ``(timestamp_ms, randomness)``.

    Case-insensitive; rejects wrong length, characters outside the Crockford
    alphabet, and values overflowing 128 bits.
    """
    if not isinstance(ulid, str):
        raise TypeError(f"ulid must be a str, got {type(ulid).__name__}")
    if len(ulid) != ULID_LENGTH:
        raise ValueError(f"ulid must be {ULID_LENGTH} characters, got {len(ulid)}")
    value = 0
    for ch in ulid.upper():
        digit = _DECODE.get(ch)
        if digit is None:
            raise ValueError(f"invalid ULID character: {ch!r}")
        value = (value << 5) | digit
    if value >> 128:
        raise ValueError("ulid overflows 128 bits (first character must be 0-7)")
    return value >> 80, value & MAX_RANDOMNESS


def monotonic_next(previous: str | None, timestamp_ms: int, randomness: int) -> str:
    """Return the next monotonic ULID.

    With no ``previous`` or a strictly newer timestamp, encode the given
    values. Otherwise (same or older timestamp) reuse the previous timestamp
    and increment its randomness by one. Raises ``OverflowError`` if the
    randomness would exceed 80 bits.
    """
    ts = _check_int(timestamp_ms, "timestamp_ms", MAX_TIMESTAMP_MS)
    rnd = _check_int(randomness, "randomness", MAX_RANDOMNESS)
    if previous is None:
        return encode_ulid(ts, rnd)
    prev_ts, prev_rnd = decode_ulid(previous)
    if ts > prev_ts:
        return encode_ulid(ts, rnd)
    if prev_rnd >= MAX_RANDOMNESS:
        raise OverflowError("randomness overflow: cannot increment monotonically")
    return encode_ulid(prev_ts, prev_rnd + 1)
