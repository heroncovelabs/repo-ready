"""Pack and unpack 64-bit Snowflake-style IDs.

Layout (most significant bit first)::

    bit 63      : reserved sign bit, always 0 (IDs stay positive signed int64)
    bits 62..22 : timestamp delta (41 bits)
    bits 21..12 : worker ID (10 bits)
    bits 11..0  : sequence (12 bits)

Pure standard library. ``pack_snowflake`` validates each field against its
bit width and raises ``ValueError`` (out of range) or ``TypeError`` (wrong
type) instead of silently truncating. ``unpack_snowflake`` rejects values
outside the unsigned 64-bit container or with the reserved sign bit set.
"""

from __future__ import annotations

from typing import NamedTuple

__all__ = [
    "MAX_SEQUENCE",
    "MAX_TIMESTAMP_DELTA",
    "MAX_WORKER_ID",
    "SEQUENCE_BITS",
    "SNOWFLAKE_BITS",
    "SnowflakeParts",
    "TIMESTAMP_BITS",
    "WORKER_ID_BITS",
    "pack_snowflake",
    "unpack_snowflake",
]

SNOWFLAKE_BITS = 64
TIMESTAMP_BITS = 41
WORKER_ID_BITS = 10
SEQUENCE_BITS = 12

MAX_TIMESTAMP_DELTA = (1 << TIMESTAMP_BITS) - 1
MAX_WORKER_ID = (1 << WORKER_ID_BITS) - 1
MAX_SEQUENCE = (1 << SEQUENCE_BITS) - 1

_WORKER_SHIFT = SEQUENCE_BITS
_TIMESTAMP_SHIFT = SEQUENCE_BITS + WORKER_ID_BITS
_SIGN_BIT = 1 << (SNOWFLAKE_BITS - 1)
_UINT64_LIMIT = 1 << SNOWFLAKE_BITS


class SnowflakeParts(NamedTuple):
    """Decoded fields of a Snowflake ID."""

    timestamp_delta: int
    worker_id: int
    sequence: int


def _check_field(name: str, value: object, maximum: int) -> int:
    # bool is a subclass of int; reject it explicitly so True/False never pass.
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if not 0 <= value <= maximum:
        raise ValueError(f"{name} must be in range 0..{maximum}, got {value}")
    return value


def pack_snowflake(timestamp_delta: int, worker_id: int, sequence: int) -> int:
    """Combine the three fields into a single 63-bit non-negative ID.

    Raises ``TypeError`` for non-int fields (including ``bool``) and
    ``ValueError`` for fields outside their bit-width range.
    """
    ts = _check_field("timestamp_delta", timestamp_delta, MAX_TIMESTAMP_DELTA)
    worker = _check_field("worker_id", worker_id, MAX_WORKER_ID)
    seq = _check_field("sequence", sequence, MAX_SEQUENCE)
    return (ts << _TIMESTAMP_SHIFT) | (worker << _WORKER_SHIFT) | seq


def unpack_snowflake(value: object) -> SnowflakeParts:
    """Split an ID into its ``(timestamp_delta, worker_id, sequence)`` fields.

    Raises ``TypeError`` for non-int input and ``ValueError`` when the value
    is outside ``0..2**64-1`` or has the reserved sign bit (bit 63) set.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"snowflake id must be an int, got {type(value).__name__}")
    if not 0 <= value < _UINT64_LIMIT:
        raise ValueError(f"snowflake id must fit in 64 unsigned bits, got {value}")
    if value & _SIGN_BIT:
        raise ValueError("snowflake id has the reserved sign bit set")
    return SnowflakeParts(
        timestamp_delta=value >> _TIMESTAMP_SHIFT,
        worker_id=(value >> _WORKER_SHIFT) & MAX_WORKER_ID,
        sequence=value & MAX_SEQUENCE,
    )
