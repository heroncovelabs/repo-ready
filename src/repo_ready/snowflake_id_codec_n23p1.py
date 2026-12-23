"""Pack and unpack 64-bit Snowflake IDs.

Layout (most significant bit first)::

    | 1 bit unused (always 0) | 41 bits timestamp delta | 10 bits worker ID | 12 bits sequence |

The timestamp delta is the number of milliseconds since a caller-chosen epoch;
this module only encodes the integer fields and never reads the clock, so the
output is fully deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass

TIMESTAMP_BITS = 41
WORKER_ID_BITS = 10
SEQUENCE_BITS = 12

MAX_TIMESTAMP_DELTA = (1 << TIMESTAMP_BITS) - 1
MAX_WORKER_ID = (1 << WORKER_ID_BITS) - 1
MAX_SEQUENCE = (1 << SEQUENCE_BITS) - 1

WORKER_ID_SHIFT = SEQUENCE_BITS
TIMESTAMP_SHIFT = SEQUENCE_BITS + WORKER_ID_BITS

MAX_SNOWFLAKE_ID = (1 << (TIMESTAMP_BITS + WORKER_ID_BITS + SEQUENCE_BITS)) - 1


@dataclass(frozen=True)
class SnowflakeParts:
    """Decoded components of a Snowflake ID."""

    timestamp_delta: int
    worker_id: int
    sequence: int


def _require_int_in_range(name: str, value: object, maximum: int) -> int:
    # bool is a subclass of int but is never a meaningful field value.
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0 or value > maximum:
        raise ValueError(f"{name} must be in [0, {maximum}], got {value}")
    return value


def pack_snowflake(timestamp_delta: int, worker_id: int, sequence: int) -> int:
    """Pack the three fields into a non-negative 64-bit Snowflake ID.

    Raises ``TypeError`` for non-integer inputs and ``ValueError`` when a field
    does not fit in its bit width.
    """
    timestamp_delta = _require_int_in_range(
        "timestamp_delta", timestamp_delta, MAX_TIMESTAMP_DELTA
    )
    worker_id = _require_int_in_range("worker_id", worker_id, MAX_WORKER_ID)
    sequence = _require_int_in_range("sequence", sequence, MAX_SEQUENCE)
    return (
        (timestamp_delta << TIMESTAMP_SHIFT)
        | (worker_id << WORKER_ID_SHIFT)
        | sequence
    )


def unpack_snowflake(snowflake_id: int) -> SnowflakeParts:
    """Split a Snowflake ID into its timestamp delta, worker ID and sequence.

    Raises ``TypeError`` for non-integer inputs and ``ValueError`` for negative
    IDs or IDs with the reserved sign bit (or any higher bit) set.
    """
    snowflake_id = _require_int_in_range("snowflake_id", snowflake_id, MAX_SNOWFLAKE_ID)
    return SnowflakeParts(
        timestamp_delta=snowflake_id >> TIMESTAMP_SHIFT,
        worker_id=(snowflake_id >> WORKER_ID_SHIFT) & MAX_WORKER_ID,
        sequence=snowflake_id & MAX_SEQUENCE,
    )
