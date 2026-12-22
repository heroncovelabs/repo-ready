"""Encode and decode ULIDs from explicit timestamps and randomness.

A ULID is 128 bits: a 48-bit millisecond timestamp followed by 80 bits of
randomness, rendered as 26 Crockford base32 characters. Nothing here reads a
clock or a random source; callers supply both, so output is deterministic.

``MonotonicUlidEncoder`` implements the ULID monotonic rule: when the supplied
timestamp does not advance past the previous one, the previous randomness is
incremented by one (keeping the previous timestamp) so identifiers stay
strictly increasing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Union

ALPHABET = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
ULID_LENGTH = 26
TIMESTAMP_BITS = 48
RANDOMNESS_BITS = 80
RANDOMNESS_BYTES = RANDOMNESS_BITS // 8
MAX_TIMESTAMP_MS = (1 << TIMESTAMP_BITS) - 1
MAX_RANDOMNESS = (1 << RANDOMNESS_BITS) - 1

_DECODE_MAP = {char: index for index, char in enumerate(ALPHABET)}
# Crockford aliases for visually ambiguous characters.
_DECODE_MAP.update({"I": 1, "L": 1, "O": 0})

Randomness = Union[int, bytes]


@dataclass(frozen=True)
class DecodedUlid:
    timestamp_ms: int
    randomness: int


def _validate_timestamp(timestamp_ms: int) -> int:
    if isinstance(timestamp_ms, bool) or not isinstance(timestamp_ms, int):
        raise TypeError(
            f"timestamp_ms must be an int, got {type(timestamp_ms).__name__}"
        )
    if not 0 <= timestamp_ms <= MAX_TIMESTAMP_MS:
        raise ValueError(
            f"timestamp_ms must be between 0 and {MAX_TIMESTAMP_MS}, "
            f"got {timestamp_ms}"
        )
    return timestamp_ms


def _validate_randomness(randomness: Randomness) -> int:
    if isinstance(randomness, (bytes, bytearray)):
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
            f"randomness must be between 0 and {MAX_RANDOMNESS}, got {randomness}"
        )
    return randomness


def encode_ulid(timestamp_ms: int, randomness: Randomness) -> str:
    """Return the 26-character Crockford base32 ULID for the given parts."""
    value = (_validate_timestamp(timestamp_ms) << RANDOMNESS_BITS) | (
        _validate_randomness(randomness)
    )
    chars = []
    for _ in range(ULID_LENGTH):
        chars.append(ALPHABET[value & 0x1F])
        value >>= 5
    return "".join(reversed(chars))


def decode_ulid(ulid: str) -> DecodedUlid:
    """Parse a ULID string (case-insensitive, Crockford aliases allowed)."""
    if not isinstance(ulid, str):
        raise TypeError(f"ulid must be a str, got {type(ulid).__name__}")
    if len(ulid) != ULID_LENGTH:
        raise ValueError(
            f"ulid must be {ULID_LENGTH} characters long, got {len(ulid)}"
        )
    value = 0
    for position, char in enumerate(ulid.upper()):
        digit = _DECODE_MAP.get(char)
        if digit is None:
            raise ValueError(
                f"invalid Crockford base32 character {ulid[position]!r} "
                f"at position {position}"
            )
        value = (value << 5) | digit
    if value >> (TIMESTAMP_BITS + RANDOMNESS_BITS):
        raise ValueError(f"ulid {ulid!r} exceeds 128 bits")
    return DecodedUlid(
        timestamp_ms=value >> RANDOMNESS_BITS,
        randomness=value & MAX_RANDOMNESS,
    )


class MonotonicUlidEncoder:
    """Produce strictly increasing ULIDs from caller-supplied inputs."""

    def __init__(self) -> None:
        self._last: Optional[DecodedUlid] = None

    def encode(self, timestamp_ms: int, randomness: Randomness) -> str:
        """Encode a ULID, incrementing randomness if time has not advanced.

        Raises ``OverflowError`` when the randomness for the current
        millisecond is exhausted.
        """
        timestamp_ms = _validate_timestamp(timestamp_ms)
        random_value = _validate_randomness(randomness)
        last = self._last
        if last is not None and timestamp_ms <= last.timestamp_ms:
            if last.randomness == MAX_RANDOMNESS:
                raise OverflowError(
                    f"randomness exhausted for timestamp {last.timestamp_ms}"
                )
            timestamp_ms = last.timestamp_ms
            random_value = last.randomness + 1
        self._last = DecodedUlid(timestamp_ms, random_value)
        return encode_ulid(timestamp_ms, random_value)
