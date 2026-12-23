"""Crockford base32 ULID encoding, decoding and monotonic generation.

A ULID is 128 bits: a 48-bit millisecond timestamp followed by 80 bits of
randomness, rendered as 26 Crockford base32 characters.  ``encode_ulid`` and
``decode_ulid`` convert between ``(timestamp_ms, randomness)`` pairs and the
text form.  ``MonotonicULIDGenerator`` yields strictly increasing ULIDs: within
the same millisecond the previous randomness is incremented by one instead of
drawing a new value.

Decoding accepts lowercase input and the Crockford aliases ``I``/``L`` (for
``1``) and ``O`` (for ``0``).  All invalid input raises ``ValueError`` (or
``TypeError`` for wrong argument types) without echoing the input back.
"""

from __future__ import annotations

ALPHABET = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
ULID_LENGTH = 26
MAX_TIMESTAMP_MS = (1 << 48) - 1
MAX_RANDOMNESS = (1 << 80) - 1

_DECODE_MAP = {ch: i for i, ch in enumerate(ALPHABET)}
_DECODE_MAP.update({ch.lower(): i for ch, i in list(_DECODE_MAP.items())})
_DECODE_MAP.update({"I": 1, "i": 1, "L": 1, "l": 1, "O": 0, "o": 0})


def _check_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    return value


def encode_ulid(timestamp_ms: int, randomness: int) -> str:
    """Encode a millisecond timestamp and 80-bit randomness as a 26-char ULID."""
    ts = _check_int(timestamp_ms, "timestamp_ms")
    rnd = _check_int(randomness, "randomness")
    if not 0 <= ts <= MAX_TIMESTAMP_MS:
        raise ValueError(f"timestamp_ms must be in 0..{MAX_TIMESTAMP_MS}")
    if not 0 <= rnd <= MAX_RANDOMNESS:
        raise ValueError(f"randomness must be in 0..{MAX_RANDOMNESS}")
    value = (ts << 80) | rnd
    chars = []
    for _ in range(ULID_LENGTH):
        chars.append(ALPHABET[value & 0x1F])
        value >>= 5
    return "".join(reversed(chars))


def decode_ulid(text: str) -> tuple[int, int]:
    """Decode a 26-char Crockford ULID into ``(timestamp_ms, randomness)``."""
    if not isinstance(text, str):
        raise TypeError("ULID must be a str")
    if len(text) != ULID_LENGTH:
        raise ValueError(f"ULID must be exactly {ULID_LENGTH} characters")
    value = 0
    for ch in text:
        digit = _DECODE_MAP.get(ch)
        if digit is None:
            raise ValueError("ULID contains an invalid character")
        value = (value << 5) | digit
    if value >> 128:
        raise ValueError("ULID overflows 128 bits")
    return value >> 80, value & MAX_RANDOMNESS


class MonotonicULIDGenerator:
    """Produce strictly increasing ULIDs.

    ``next_ulid(timestamp_ms, randomness)`` uses the supplied randomness for a
    new millisecond.  When the timestamp equals the previous one, the previous
    randomness is incremented by one.  A timestamp that moves backwards raises
    ``ValueError``; an increment past the 80-bit maximum raises
    ``OverflowError``.
    """

    def __init__(self) -> None:
        self._last: tuple[int, int] | None = None

    def next_ulid(self, timestamp_ms: int, randomness: int) -> str:
        ts = _check_int(timestamp_ms, "timestamp_ms")
        rnd = _check_int(randomness, "randomness")
        if not 0 <= ts <= MAX_TIMESTAMP_MS:
            raise ValueError(f"timestamp_ms must be in 0..{MAX_TIMESTAMP_MS}")
        if not 0 <= rnd <= MAX_RANDOMNESS:
            raise ValueError(f"randomness must be in 0..{MAX_RANDOMNESS}")
        if self._last is not None:
            last_ts, last_rnd = self._last
            if ts < last_ts:
                raise ValueError("timestamp_ms must not move backwards")
            if ts == last_ts:
                if last_rnd == MAX_RANDOMNESS:
                    raise OverflowError("randomness overflow within the same millisecond")
                rnd = last_rnd + 1
        self._last = (ts, rnd)
        return encode_ulid(ts, rnd)
