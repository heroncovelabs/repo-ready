"""Encode and decode ULIDs from explicit timestamps and randomness.

A ULID is a 128-bit identifier: a 48-bit big-endian millisecond Unix
timestamp followed by 80 bits of randomness, written as 26 characters of
Crockford base32 (``0123456789ABCDEFGHJKMNPQRSTVWXYZ``).  The first character
carries only 3 bits, so the largest valid ULID is ``7ZZZZZZZZZZZZZZZZZZZZZZZZZ``.

Nothing here reads a clock or a random source: callers pass both components
explicitly, so output is fully deterministic.  Randomness may be given as an
``int`` in ``[0, 2**80)`` or as exactly 10 ``bytes``.

Decoding is case-insensitive and accepts Crockford's aliases (``I``/``L``
for ``1`` and ``O`` for ``0``).  Encoding always emits canonical upper case.

:class:`MonotonicUlidEncoder` implements the spec's monotonic mode: within
the same millisecond the previous randomness is incremented by one instead of
using the supplied value, so successive ULIDs sort strictly increasing.
Overflowing the 80-bit randomness or passing a timestamp earlier than the
previous one raises :class:`ValueError`.  Only the standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "ENCODING",
    "MAX_RANDOMNESS",
    "MAX_TIMESTAMP",
    "ULID_LENGTH",
    "DecodedUlid",
    "MonotonicUlidEncoder",
    "decode_ulid",
    "encode_ulid",
]

ENCODING = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
ULID_LENGTH = 26
TIMESTAMP_BITS = 48
RANDOMNESS_BITS = 80
RANDOMNESS_BYTES = RANDOMNESS_BITS // 8
MAX_TIMESTAMP = (1 << TIMESTAMP_BITS) - 1
MAX_RANDOMNESS = (1 << RANDOMNESS_BITS) - 1

_DECODING = {char: index for index, char in enumerate(ENCODING)}
_DECODING.update({"I": 1, "L": 1, "O": 0})


@dataclass(frozen=True)
class DecodedUlid:
    """The two components of a decoded ULID."""

    timestamp_ms: int
    randomness: int

    @property
    def randomness_bytes(self) -> bytes:
        """Randomness as 10 big-endian bytes."""
        return self.randomness.to_bytes(RANDOMNESS_BYTES, "big")


def _validate_timestamp(timestamp_ms: int) -> int:
    if isinstance(timestamp_ms, bool) or not isinstance(timestamp_ms, int):
        raise TypeError(
            f"timestamp_ms must be an int, got {type(timestamp_ms).__name__}"
        )
    if not 0 <= timestamp_ms <= MAX_TIMESTAMP:
        raise ValueError(
            f"timestamp_ms must be in [0, {MAX_TIMESTAMP}], got {timestamp_ms}"
        )
    return timestamp_ms


def _validate_randomness(randomness: int | bytes) -> int:
    if isinstance(randomness, bytes):
        if len(randomness) != RANDOMNESS_BYTES:
            raise ValueError(
                f"randomness bytes must be exactly {RANDOMNESS_BYTES} long, "
                f"got {len(randomness)}"
            )
        return int.from_bytes(randomness, "big")
    if isinstance(randomness, bool) or not isinstance(randomness, int):
        raise TypeError(
            f"randomness must be an int or bytes, got {type(randomness).__name__}"
        )
    if not 0 <= randomness <= MAX_RANDOMNESS:
        raise ValueError(
            f"randomness must be in [0, {MAX_RANDOMNESS}], got {randomness}"
        )
    return randomness


def encode_ulid(timestamp_ms: int, randomness: int | bytes) -> str:
    """Return the canonical 26-character ULID for the given components."""
    value = (_validate_timestamp(timestamp_ms) << RANDOMNESS_BITS) | (
        _validate_randomness(randomness)
    )
    chars = []
    for _ in range(ULID_LENGTH):
        chars.append(ENCODING[value & 0x1F])
        value >>= 5
    return "".join(reversed(chars))


def decode_ulid(ulid: str) -> DecodedUlid:
    """Parse a ULID string into its timestamp and randomness."""
    if not isinstance(ulid, str):
        raise TypeError(f"ulid must be a str, got {type(ulid).__name__}")
    if len(ulid) != ULID_LENGTH:
        raise ValueError(
            f"ulid must be {ULID_LENGTH} characters long, got {len(ulid)}"
        )
    value = 0
    for position, char in enumerate(ulid.upper()):
        digit = _DECODING.get(char)
        if digit is None:
            raise ValueError(
                f"invalid Crockford base32 character {ulid[position]!r} "
                f"at position {position}"
            )
        value = (value << 5) | digit
    if value >> (TIMESTAMP_BITS + RANDOMNESS_BITS):
        raise ValueError(f"ulid {ulid!r} exceeds the 128-bit maximum")
    return DecodedUlid(
        timestamp_ms=value >> RANDOMNESS_BITS,
        randomness=value & MAX_RANDOMNESS,
    )


class MonotonicUlidEncoder:
    """Stateful encoder producing strictly increasing ULIDs.

    The first ULID for a millisecond uses the supplied randomness; later
    ULIDs in the same millisecond ignore it and increment the previous
    randomness by one.
    """

    def __init__(self) -> None:
        self._last_timestamp: int | None = None
        self._last_randomness = 0

    @property
    def last(self) -> str | None:
        """The most recently produced ULID, or ``None`` before the first."""
        if self._last_timestamp is None:
            return None
        return encode_ulid(self._last_timestamp, self._last_randomness)

    def encode(self, timestamp_ms: int, randomness: int | bytes) -> str:
        """Return the next ULID for ``timestamp_ms``."""
        timestamp_ms = _validate_timestamp(timestamp_ms)
        value = _validate_randomness(randomness)
        last_timestamp = self._last_timestamp
        if last_timestamp is not None and timestamp_ms < last_timestamp:
            raise ValueError(
                f"timestamp_ms {timestamp_ms} is earlier than the previous "
                f"timestamp {last_timestamp}"
            )
        if timestamp_ms == last_timestamp:
            if self._last_randomness == MAX_RANDOMNESS:
                raise ValueError(
                    f"randomness overflow within millisecond {timestamp_ms}"
                )
            value = self._last_randomness + 1
        self._last_timestamp = timestamp_ms
        self._last_randomness = value
        return encode_ulid(timestamp_ms, value)
