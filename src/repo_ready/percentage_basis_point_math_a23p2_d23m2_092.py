"""Exact Decimal basis-point allocation with largest-remainder rounding.

``allocate_by_bps`` splits a Decimal total into shares weighted by basis
points (1 bp = 1/10,000). All arithmetic is done on integers, so results do
not depend on the active ``decimal`` context, and the shares always sum to
exactly the original total.
"""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal

BPS_PER_WHOLE = 10_000
DEFAULT_QUANTUM = Decimal("0.01")


def _scaled_int(value: Decimal, exponent: int) -> int:
    """Return ``value`` as an exact integer count of ``10**exponent`` units."""
    sign, digits, value_exponent = value.as_tuple()
    coefficient = int("".join(map(str, digits)) or "0")
    if sign:
        coefficient = -coefficient
    return coefficient * 10 ** (value_exponent - exponent)


def _require_finite_decimal(name: str, value: object) -> Decimal:
    if not isinstance(value, Decimal):
        raise TypeError(f"{name} must be a Decimal, got {type(value).__name__}")
    if not value.is_finite():
        raise ValueError(f"{name} must be finite, got {value}")
    return value


def _validate_weights(weights_bps: Sequence[int]) -> list[int]:
    if isinstance(weights_bps, (str, bytes)) or not isinstance(weights_bps, Sequence):
        raise TypeError("weights_bps must be a sequence of integers")
    weights = list(weights_bps)
    if not weights:
        raise ValueError("weights_bps must not be empty")
    for index, weight in enumerate(weights):
        if isinstance(weight, bool) or not isinstance(weight, int):
            raise TypeError(
                f"weights_bps[{index}] must be an int, got {type(weight).__name__}"
            )
        if weight < 0:
            raise ValueError(f"weights_bps[{index}] must be non-negative, got {weight}")
    total_bps = sum(weights)
    if total_bps != BPS_PER_WHOLE:
        raise ValueError(
            f"weights_bps must sum to {BPS_PER_WHOLE}, got {total_bps}"
        )
    return weights


def allocate_by_bps(
    total: Decimal,
    weights_bps: Sequence[int],
    quantum: Decimal = DEFAULT_QUANTUM,
) -> list[Decimal]:
    """Split ``total`` into shares proportional to ``weights_bps``.

    ``weights_bps`` must be non-negative integers summing to 10,000. Each
    share is a multiple of ``quantum``; ``total`` must be one too. Shares are
    floored to the quantum and the leftover units go one each to the largest
    remainders, ties broken by lowest index. Negative totals are allocated by
    magnitude and negated, so the rounding is symmetric around zero.
    """
    total = _require_finite_decimal("total", total)
    quantum = _require_finite_decimal("quantum", quantum)
    if quantum <= 0:
        raise ValueError(f"quantum must be positive, got {quantum}")
    weights = _validate_weights(weights_bps)

    quantum_exponent = quantum.as_tuple().exponent
    common_exponent = min(total.as_tuple().exponent, quantum_exponent)
    total_scaled = _scaled_int(total, common_exponent)
    quantum_scaled = _scaled_int(quantum, common_exponent)
    units, leftover_scaled = divmod(abs(total_scaled), quantum_scaled)
    if leftover_scaled:
        raise ValueError(f"total {total} is not a multiple of quantum {quantum}")

    floors: list[int] = []
    remainders: list[int] = []
    for weight in weights:
        floor, remainder = divmod(units * weight, BPS_PER_WHOLE)
        floors.append(floor)
        remainders.append(remainder)

    leftover_units = units - sum(floors)
    by_largest_remainder = sorted(
        range(len(weights)), key=lambda index: (-remainders[index], index)
    )
    for index in by_largest_remainder[:leftover_units]:
        floors[index] += 1

    sign = -1 if total_scaled < 0 else 1
    quantum_coefficient = _scaled_int(quantum, quantum_exponent)
    return [
        Decimal(f"{sign * share * quantum_coefficient}E{quantum_exponent}")
        for share in floors
    ]
