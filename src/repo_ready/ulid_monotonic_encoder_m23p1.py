"""Deterministic 26-character Crockford ULID encoder/decoder with monotonic increment.

A ULID is a 48-bit millisecond timestamp followed by 80 bits of randomness,
encoded as 10 + 16 Crockford base32 characters.  ``encode`` and ``decode``
work on explicit values; ``MonotonicEncoder`` increments the randomness when
the same millisecond is seen again.  Only the standard library is used.
"""

from __future__ import annotations

__all__ = [
    "ALPHABET",
    "MAX_RANDOMNESS",
    "MAX_TIMESTAMP_MS",
    "ULID_LENGTH",
    "MonotonicEncoder",
    "decode",
    "encode",
]

ALPHABET = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
ULID_LENGTH = 26
MAX_TIMESTAMP_MS = (1 << 48) - 1
MAX_RANDOMNESS = (1 << 80) - 1

_DECODE = {c: i for i, c in enumerate(ALPHABET)}


def _check_int(name: str, value: int, maximum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    if value < 0 or value > maximum:
        raise ValueError(f"{name} must be between 0 and {maximum}")


def _b32(value: int, length: int) -> str:
    chars = []
    for _ in range(length):
        chars.append(ALPHABET[value & 31])
        value >>= 5
    return "".join(reversed(chars))


def encode(timestamp_ms: int, randomness: int) -> str:
    """Encode a timestamp (48-bit ms) and randomness (80-bit int) as a ULID."""
    _check_int("timestamp_ms", timestamp_ms, MAX_TIMESTAMP_MS)
    _check_int("randomness", randomness, MAX_RANDOMNESS)
    return _b32(timestamp_ms, 10) + _b32(randomness, 16)


def decode(ulid: str) -> tuple[int, int]:
    """Decode a ULID into ``(timestamp_ms, randomness)``.

    Lowercase input is accepted.  Raises ``ValueError`` for wrong length,
    invalid characters, or a value exceeding 128 bits.
    """
    if not isinstance(ulid, str):
        raise TypeError("ulid must be a str")
    if len(ulid) != ULID_LENGTH:
        raise ValueError(f"ulid must be {ULID_LENGTH} characters")
    value = 0
    for ch in ulid.upper():
        digit = _DECODE.get(ch)
        if digit is None:
            raise ValueError(f"invalid character in ulid: {ch!r}")
        value = (value << 5) | digit
    if value >> 128:
        raise ValueError("ulid overflows 128 bits")
    return value >> 80, value & MAX_RANDOMNESS


class MonotonicEncoder:
    """Generate strictly increasing ULIDs from explicit inputs."""

    def __init__(self) -> None:
        self._last_ts: int | None = None
        self._last_rand = 0

    def generate(self, timestamp_ms: int, randomness: int) -> str:
        """Return a ULID; same-or-older timestamps increment the previous randomness.

        Raises ``OverflowError`` if the 80-bit randomness would overflow.
        """
        _check_int("timestamp_ms", timestamp_ms, MAX_TIMESTAMP_MS)
        _check_int("randomness", randomness, MAX_RANDOMNESS)
        if self._last_ts is not None and timestamp_ms <= self._last_ts:
            if self._last_rand >= MAX_RANDOMNESS:
                raise OverflowError("randomness overflow within one millisecond")
            timestamp_ms = self._last_ts
            randomness = self._last_rand + 1
        self._last_ts = timestamp_ms
        self._last_rand = randomness
        return encode(timestamp_ms, randomness)
