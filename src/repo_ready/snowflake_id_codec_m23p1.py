"""Pack and unpack 64-bit Snowflake IDs.

The layout is the conventional one, from most to least significant bit:

* 1 sign bit, always zero, so IDs fit in a signed 64-bit integer.
* 41 bits of timestamp delta (elapsed ticks since a caller-chosen epoch).
* 10 bits of worker ID.
* 12 bits of sequence number.

The codec never reads the clock: callers supply the timestamp delta.  Values
that do not fit their field are rejected rather than truncated or masked.

Only the Python standard library is used; results are deterministic.
"""

from __future__ import annotations

from typing import NamedTuple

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


class SnowflakeParts(NamedTuple):
    """The fields of a decoded Snowflake ID."""

    timestamp_delta: int
    worker_id: int
    sequence: int


def _check_range(name: str, value: int, maximum: int) -> None:
    """Require ``value`` to be a non-bool int in ``[0, maximum]``."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if not 0 <= value <= maximum:
        raise ValueError(f"{name} must be between 0 and {maximum}, got {value}")


def pack_snowflake_id(timestamp_delta: int, worker_id: int, sequence: int) -> int:
    """Pack the three fields into a Snowflake ID.

    Raises :class:`TypeError` if a field is not an int (bools are rejected) and
    :class:`ValueError` if a field is negative or exceeds its bit width.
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
    """Split a Snowflake ID into its three fields.

    Raises :class:`TypeError` if ``snowflake_id`` is not an int (bools are
    rejected) and :class:`ValueError` if it is negative or sets the sign bit or
    any higher bit.
    """
    _check_range("snowflake_id", snowflake_id, MAX_SNOWFLAKE_ID)
    return SnowflakeParts(
        timestamp_delta=snowflake_id >> _TIMESTAMP_SHIFT,
        worker_id=(snowflake_id >> _WORKER_ID_SHIFT) & MAX_WORKER_ID,
        sequence=snowflake_id & MAX_SEQUENCE,
    )
