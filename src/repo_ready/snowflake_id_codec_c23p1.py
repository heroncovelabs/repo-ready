"""Pack and unpack 64-bit Snowflake-style IDs.

Layout (most significant bit first, sign bit always 0)::

    | 1 bit sign | 41 bits timestamp delta | 10 bits worker ID | 12 bits sequence |

All functions are pure and deterministic. Every input is range-checked against
its bit width and invalid values raise ``ValueError`` (or ``TypeError`` for
non-integer input); booleans are rejected even though they are ``int``.
"""

from __future__ import annotations

from typing import NamedTuple

SIGN_BITS = 1
TIMESTAMP_BITS = 41
WORKER_BITS = 10
SEQUENCE_BITS = 12

TOTAL_BITS = SIGN_BITS + TIMESTAMP_BITS + WORKER_BITS + SEQUENCE_BITS
if TOTAL_BITS != 64:  # pragma: no cover - guards the layout constants
    raise AssertionError("Snowflake layout must total 64 bits")

MAX_TIMESTAMP = (1 << TIMESTAMP_BITS) - 1
MAX_WORKER_ID = (1 << WORKER_BITS) - 1
MAX_SEQUENCE = (1 << SEQUENCE_BITS) - 1
MAX_ID = (1 << (TOTAL_BITS - SIGN_BITS)) - 1

WORKER_SHIFT = SEQUENCE_BITS
TIMESTAMP_SHIFT = SEQUENCE_BITS + WORKER_BITS


class SnowflakeParts(NamedTuple):
    """The three fields encoded in a Snowflake-style ID."""

    timestamp: int
    worker_id: int
    sequence: int


def _check_int(name: str, value: object, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if not 0 <= value <= maximum:
        raise ValueError(f"{name} must be in [0, {maximum}], got {value}")
    return value


def pack(timestamp: int, worker_id: int, sequence: int) -> int:
    """Encode ``timestamp`` (delta), ``worker_id`` and ``sequence`` into one ID."""
    ts = _check_int("timestamp", timestamp, MAX_TIMESTAMP)
    worker = _check_int("worker_id", worker_id, MAX_WORKER_ID)
    seq = _check_int("sequence", sequence, MAX_SEQUENCE)
    return (ts << TIMESTAMP_SHIFT) | (worker << WORKER_SHIFT) | seq


def unpack(snowflake_id: int) -> SnowflakeParts:
    """Decode an ID produced by :func:`pack` back into its three fields.

    Raises ``ValueError`` if the value is outside ``[0, MAX_ID]``, which is the
    range of non-negative 63-bit values (the sign bit must be clear).
    """
    value = _check_int("snowflake_id", snowflake_id, MAX_ID)
    return SnowflakeParts(
        timestamp=value >> TIMESTAMP_SHIFT,
        worker_id=(value >> WORKER_SHIFT) & MAX_WORKER_ID,
        sequence=value & MAX_SEQUENCE,
    )


def pack_parts(parts: SnowflakeParts) -> int:
    """Encode a :class:`SnowflakeParts` tuple; equivalent to ``pack(*parts)``."""
    return pack(parts.timestamp, parts.worker_id, parts.sequence)


__all__ = [
    "MAX_ID",
    "MAX_SEQUENCE",
    "MAX_TIMESTAMP",
    "MAX_WORKER_ID",
    "SnowflakeParts",
    "pack",
    "pack_parts",
    "unpack",
]
