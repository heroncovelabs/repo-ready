"""Pack and unpack 64-bit Snowflake IDs.

An ID is laid out from the most significant bit to the least significant bit as:

* 1 sign bit, always zero, so every ID fits in a signed 64-bit integer.
* 41 bits of timestamp delta (time elapsed since a caller-chosen epoch).
* 10 bits of worker ID.
* 12 bits of sequence number.

The codec never reads a clock: callers supply the timestamp delta themselves.
Non-integer arguments (including ``bool``) raise :class:`TypeError`; integers
that do not fit their bit width raise :class:`ValueError`.  Values are never
truncated or masked into range.

Only the Python standard library is used; results are deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = [
    "MAX_SEQUENCE",
    "MAX_SNOWFLAKE_ID",
    "MAX_TIMESTAMP_DELTA",
    "MAX_WORKER_ID",
    "SEQUENCE_BITS",
    "TIMESTAMP_BITS",
    "WORKER_ID_BITS",
    "SnowflakeParts",
    "pack_snowflake_id",
    "unpack_snowflake_id",
]

TIMESTAMP_BITS = 41
WORKER_ID_BITS = 10
SEQUENCE_BITS = 12

MAX_TIMESTAMP_DELTA = (1 << TIMESTAMP_BITS) - 1
MAX_WORKER_ID = (1 << WORKER_ID_BITS) - 1
MAX_SEQUENCE = (1 << SEQUENCE_BITS) - 1
MAX_SNOWFLAKE_ID = (1 << (TIMESTAMP_BITS + WORKER_ID_BITS + SEQUENCE_BITS)) - 1

_WORKER_ID_SHIFT = SEQUENCE_BITS
_TIMESTAMP_SHIFT = SEQUENCE_BITS + WORKER_ID_BITS


@dataclass(frozen=True)
class SnowflakeParts:
    """The three fields encoded in a Snowflake ID."""

    timestamp_delta: int
    worker_id: int
    sequence: int


def _check_range(name: str, value: int, maximum: int) -> None:
    """Raise unless ``value`` is an integer in ``0..maximum`` inclusive."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if not 0 <= value <= maximum:
        raise ValueError(f"{name} must be between 0 and {maximum}, got {value}")


def pack_snowflake_id(timestamp_delta: int, worker_id: int, sequence: int) -> int:
    """Pack the three fields into a Snowflake ID.

    Raises :class:`TypeError` for a non-integer field and :class:`ValueError`
    for a field that is negative or exceeds its bit width.
    """
    _check_range("timestamp_delta", timestamp_delta, MAX_TIMESTAMP_DELTA)
    _check_range("worker_id", worker_id, MAX_WORKER_ID)
    _check_range("sequence", sequence, MAX_SEQUENCE)
    return (
        (timestamp_delta << _TIMESTAMP_SHIFT)
        | (worker_id << _WORKER_ID_SHIFT)
        | sequence
    )


def unpack_snowflake_id(snowflake_id: int) -> SnowflakeParts:
    """Split a Snowflake ID into its fields.

    Raises :class:`TypeError` for a non-integer ID and :class:`ValueError` for
    an ID that is negative or has the sign bit (or any higher bit) set.
    """
    _check_range("snowflake_id", snowflake_id, MAX_SNOWFLAKE_ID)
    return SnowflakeParts(
        timestamp_delta=snowflake_id >> _TIMESTAMP_SHIFT,
        worker_id=(snowflake_id >> _WORKER_ID_SHIFT) & MAX_WORKER_ID,
        sequence=snowflake_id & MAX_SEQUENCE,
    )
