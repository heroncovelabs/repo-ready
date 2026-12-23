"""Encode and decode 26-character Crockford base32 ULIDs.

A ULID packs a 48-bit millisecond timestamp and 80 bits of randomness into a
128-bit integer, rendered as 26 Crockford base32 characters (10 for the
timestamp, 16 for the randomness).  Nothing here reads the clock or draws
random numbers: callers pass both parts explicitly, so identical input always
yields identical output.

``encode_ulid`` and ``decode_ulid`` convert between the parts and the text
form.  ``next_monotonic_ulid`` implements monotonic generation: when the new
timestamp is not later than the previous ULID's timestamp, the previous
timestamp is kept and its randomness is incremented by one, so the result
always sorts strictly after the previous ULID.  ``MonotonicUlidEncoder``
wraps that rule with the previous ULID held as state.

Invalid input raises ``TypeError`` (wrong type) or ``ValueError`` (out of
range, malformed text, or randomness overflow).  Only the standard library is
used.
"""

from __future__ import annotations

from typing import NamedTuple

__all__ = [
    "CROCKFORD_ALPHABET",
    "MAX_RANDOMNESS",
    "MAX_TIMESTAMP_MS",
    "ULID_LENGTH",
    "DecodedUlid",
    "MonotonicUlidEncoder",
    "decode_ulid",
    "encode_ulid",
    "next_monotonic_ulid",
]

CROCKFORD_ALPHABET = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
ULID_LENGTH = 26
TIMESTAMP_BITS = 48
RANDOMNESS_BITS = 80
MAX_TIMESTAMP_MS = (1 << TIMESTAMP_BITS) - 1
MAX_RANDOMNESS = (1 << RANDOMNESS_BITS) - 1

_DECODE_MAP = {char: index for index, char in enumerate(CROCKFORD_ALPHABET)}


class DecodedUlid(NamedTuple):
    """The two components of a ULID."""

    timestamp_ms: int
    randomness: int


def _check_int(name: str, value: object, maximum: int) -> int:
    # ``bool`` is an ``int`` subclass but never a meaningful timestamp or nonce.
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if not 0 <= value <= maximum:
        raise ValueError(f"{name} must be between 0 and {maximum}, got {value}")
    return value


def encode_ulid(timestamp_ms: int, randomness: int) -> str:
    """Return the 26-character ULID for ``timestamp_ms`` and ``randomness``.

    ``timestamp_ms`` must fit in 48 bits and ``randomness`` in 80 bits.
    """
    _check_int("timestamp_ms", timestamp_ms, MAX_TIMESTAMP_MS)
    _check_int("randomness", randomness, MAX_RANDOMNESS)
    value = (timestamp_ms << RANDOMNESS_BITS) | randomness
    chars = []
    for _ in range(ULID_LENGTH):
        chars.append(CROCKFORD_ALPHABET[value & 0x1F])
        value >>= 5
    return "".join(reversed(chars))


def decode_ulid(ulid: str) -> DecodedUlid:
    """Split ``ulid`` into its timestamp and randomness.

    Decoding is case-insensitive.  The text must be exactly 26 Crockford
    base32 characters and must not exceed the 128-bit maximum
    (``7ZZZZZZZZZZZZZZZZZZZZZZZZZ``).
    """
    if not isinstance(ulid, str):
        raise TypeError(f"ulid must be a str, got {type(ulid).__name__}")
    if len(ulid) != ULID_LENGTH:
        raise ValueError(f"ulid must be {ULID_LENGTH} characters, got {len(ulid)}")
    value = 0
    for position, char in enumerate(ulid.upper()):
        digit = _DECODE_MAP.get(char)
        if digit is None:
            raise ValueError(f"invalid Crockford base32 character {ulid[position]!r} at index {position}")
        value = (value << 5) | digit
    if value >> (TIMESTAMP_BITS + RANDOMNESS_BITS):
        raise ValueError("ulid exceeds the 128-bit maximum")
    return DecodedUlid(value >> RANDOMNESS_BITS, value & MAX_RANDOMNESS)


def next_monotonic_ulid(previous: str | None, timestamp_ms: int, randomness: int) -> str:
    """Return a ULID that sorts strictly after ``previous``.

    With no ``previous`` ULID, or when ``timestamp_ms`` is later than its
    timestamp, this is ``encode_ulid(timestamp_ms, randomness)``.  Otherwise
    (same millisecond, or the clock moved backwards) the previous timestamp is
    kept and the previous randomness is incremented by one; ``randomness`` is
    still validated but unused.  Raises ``ValueError`` if the increment would
    overflow 80 bits.
    """
    _check_int("timestamp_ms", timestamp_ms, MAX_TIMESTAMP_MS)
    _check_int("randomness", randomness, MAX_RANDOMNESS)
    if previous is None:
        return encode_ulid(timestamp_ms, randomness)
    last = decode_ulid(previous)
    if timestamp_ms > last.timestamp_ms:
        return encode_ulid(timestamp_ms, randomness)
    if last.randomness == MAX_RANDOMNESS:
        raise ValueError(f"randomness overflow: cannot increment past {previous.upper()}")
    return encode_ulid(last.timestamp_ms, last.randomness + 1)


class MonotonicUlidEncoder:
    """Stateful monotonic ULID encoder that remembers the last ULID it issued."""

    def __init__(self, last: str | None = None) -> None:
        if last is not None:
            last = encode_ulid(*decode_ulid(last))
        self._last = last

    @property
    def last(self) -> str | None:
        """The most recently issued (or seeded) ULID, in canonical upper case."""
        return self._last

    def encode(self, timestamp_ms: int, randomness: int) -> str:
        """Issue the next ULID; see :func:`next_monotonic_ulid`.

        On error the stored state is left unchanged.
        """
        ulid = next_monotonic_ulid(self._last, timestamp_ms, randomness)
        self._last = ulid
        return ulid
