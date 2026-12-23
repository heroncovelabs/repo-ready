"""Pack and unpack 64-bit Snowflake IDs.

Layout (most significant first): 1 unused sign bit, 41 bit timestamp delta,
10 bit worker ID, 12 bit sequence.
"""

from __future__ import annotations

from typing import NamedTuple

TIMESTAMP_BITS = 41
WORKER_BITS = 10
SEQUENCE_BITS = 12

MAX_TIMESTAMP = (1 << TIMESTAMP_BITS) - 1
MAX_WORKER = (1 << WORKER_BITS) - 1
MAX_SEQUENCE = (1 << SEQUENCE_BITS) - 1
MAX_ID = (1 << (TIMESTAMP_BITS + WORKER_BITS + SEQUENCE_BITS)) - 1

_WORKER_SHIFT = SEQUENCE_BITS
_TIMESTAMP_SHIFT = SEQUENCE_BITS + WORKER_BITS


class SnowflakeError(ValueError):
    """Raised when a field or ID is invalid."""


class SnowflakeParts(NamedTuple):
    timestamp: int
    worker_id: int
    sequence: int


def _check(name: str, value: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise SnowflakeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0 or value > maximum:
        raise SnowflakeError(f"{name} must be in range 0..{maximum}, got {value}")
    return value


def pack_snowflake(timestamp: int, worker_id: int, sequence: int) -> int:
    """Combine the fields into a 64-bit ID, validating each bit width."""
    ts = _check("timestamp", timestamp, MAX_TIMESTAMP)
    worker = _check("worker_id", worker_id, MAX_WORKER)
    seq = _check("sequence", sequence, MAX_SEQUENCE)
    return (ts << _TIMESTAMP_SHIFT) | (worker << _WORKER_SHIFT) | seq


def unpack_snowflake(snowflake_id: int) -> SnowflakeParts:
    """Split an ID into (timestamp, worker_id, sequence)."""
    value = _check("snowflake_id", snowflake_id, MAX_ID)
    return SnowflakeParts(
        value >> _TIMESTAMP_SHIFT,
        (value >> _WORKER_SHIFT) & MAX_WORKER,
        value & MAX_SEQUENCE,
    )
