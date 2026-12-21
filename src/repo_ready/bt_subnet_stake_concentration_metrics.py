"""Compute Herfindahl and Nakamoto decentralization metrics from stake snapshots.

Inputs
------
A :class:`StakeSnapshot` records the stake held by each validator of a subnet
at one block height.  Stakes may be given as :class:`decimal.Decimal`, ``int``
or ``str``; floats and booleans are rejected so results are exact and
deterministic.

Metrics
-------
Validators holding zero stake are counted separately and excluded from the
active set.  With ``N`` active validators and stake shares ``s_i``::

    herfindahl            = sum(s_i ** 2)
    normalized_herfindahl = (herfindahl - 1/N) / (1 - 1/N)   (1 when N == 1)
    effective_validators  = 1 / herfindahl
    top_share             = max(s_i)
    nakamoto_coefficient  = smallest k such that the k largest stakes hold
                            strictly more than ``threshold`` of total stake

Arithmetic is exact (:class:`fractions.Fraction`); reported ratios are rounded
half-up to six decimal places.  Only the Python standard library is used.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from fractions import Fraction

__all__ = [
    "ConcentrationMetrics",
    "StakeSnapshot",
    "compute_concentration",
    "compute_concentration_series",
]

DEFAULT_NAKAMOTO_THRESHOLD = Decimal("0.5")
_PLACES = Decimal("0.000001")


def _to_decimal(name: str, value: object) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (Decimal, int, str)):
        raise TypeError(f"{name} must be a Decimal, int or str, got {type(value).__name__}")
    try:
        number = Decimal(value)
    except InvalidOperation:
        raise ValueError(f"{name} is not a valid decimal: {value!r}") from None
    if not number.is_finite():
        raise ValueError(f"{name} must be finite")
    return number


def _round(value: Fraction) -> Decimal:
    exact = Decimal(value.numerator) / Decimal(value.denominator)
    return exact.quantize(_PLACES, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class StakeSnapshot:
    """Validator stakes for one subnet at one block height."""

    block: int
    stakes: Mapping[str, Decimal | int | str]

    def __post_init__(self) -> None:
        if isinstance(self.block, bool) or not isinstance(self.block, int):
            raise TypeError(f"block must be an int, got {type(self.block).__name__}")
        if self.block < 0:
            raise ValueError("block must not be negative")
        if not isinstance(self.stakes, Mapping):
            raise TypeError(f"stakes must be a mapping, got {type(self.stakes).__name__}")
        if not self.stakes:
            raise ValueError("stakes must contain at least one validator")
        normalized: dict[str, Decimal] = {}
        for validator, stake in self.stakes.items():
            if not isinstance(validator, str) or not validator.strip():
                raise ValueError(f"validator id must be a non-empty string, got {validator!r}")
            amount = _to_decimal(f"stake for {validator!r}", stake)
            if amount < 0:
                raise ValueError(f"stake for {validator!r} must not be negative")
            normalized[validator] = amount
        object.__setattr__(self, "stakes", dict(sorted(normalized.items())))


@dataclass(frozen=True)
class ConcentrationMetrics:
    """Stake concentration metrics for one snapshot."""

    block: int
    total_stake: Decimal
    active_validators: int
    zero_stake_validators: int
    herfindahl: Decimal
    normalized_herfindahl: Decimal
    effective_validators: Decimal
    top_share: Decimal
    nakamoto_coefficient: int
    nakamoto_threshold: Decimal

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready mapping with decimals rendered as strings."""
        return {
            "block": self.block,
            "total_stake": str(self.total_stake),
            "active_validators": self.active_validators,
            "zero_stake_validators": self.zero_stake_validators,
            "herfindahl": str(self.herfindahl),
            "normalized_herfindahl": str(self.normalized_herfindahl),
            "effective_validators": str(self.effective_validators),
            "top_share": str(self.top_share),
            "nakamoto_coefficient": self.nakamoto_coefficient,
            "nakamoto_threshold": str(self.nakamoto_threshold),
        }


def _parse_threshold(threshold: Decimal | str) -> Decimal:
    value = _to_decimal("threshold", threshold)
    if not 0 < value < 1:
        raise ValueError("threshold must be strictly between 0 and 1")
    return value


def _nakamoto(ordered: list[Fraction], total: Fraction, threshold: Fraction) -> int:
    target = total * threshold
    cumulative = Fraction(0)
    for count, stake in enumerate(ordered, start=1):
        cumulative += stake
        if cumulative > target:
            return count
    raise AssertionError("cumulative stake never exceeded a threshold below 1")


def compute_concentration(
    snapshot: StakeSnapshot,
    threshold: Decimal | str = DEFAULT_NAKAMOTO_THRESHOLD,
) -> ConcentrationMetrics:
    """Compute concentration metrics for ``snapshot``.

    ``threshold`` is the stake fraction a coalition must strictly exceed for
    the Nakamoto coefficient; it defaults to one half.  Raises ``ValueError``
    when the snapshot holds no stake at all.
    """
    if not isinstance(snapshot, StakeSnapshot):
        raise TypeError(f"snapshot must be a StakeSnapshot, got {type(snapshot).__name__}")
    limit = _parse_threshold(threshold)

    active = sorted((Fraction(s) for s in snapshot.stakes.values() if s > 0), reverse=True)
    if not active:
        raise ValueError(f"snapshot at block {snapshot.block} has zero total stake")
    total = sum(active, Fraction(0))
    count = len(active)

    herfindahl = sum(((stake / total) ** 2 for stake in active), Fraction(0))
    if count == 1:
        normalized = Fraction(1)
    else:
        floor = Fraction(1, count)
        normalized = (herfindahl - floor) / (1 - floor)

    return ConcentrationMetrics(
        block=snapshot.block,
        total_stake=sum(snapshot.stakes.values(), Decimal(0)),
        active_validators=count,
        zero_stake_validators=len(snapshot.stakes) - count,
        herfindahl=_round(herfindahl),
        normalized_herfindahl=_round(normalized),
        effective_validators=_round(1 / herfindahl),
        top_share=_round(active[0] / total),
        nakamoto_coefficient=_nakamoto(active, total, Fraction(limit)),
        nakamoto_threshold=limit,
    )


def compute_concentration_series(
    snapshots: Iterable[StakeSnapshot],
    threshold: Decimal | str = DEFAULT_NAKAMOTO_THRESHOLD,
) -> tuple[ConcentrationMetrics, ...]:
    """Compute metrics for each snapshot, ordered by ascending block height.

    Raises ``ValueError`` when two snapshots share a block height.
    """
    series = sorted(
        (compute_concentration(snapshot, threshold) for snapshot in snapshots),
        key=lambda metrics: metrics.block,
    )
    for previous, current in zip(series, series[1:]):
        if previous.block == current.block:
            raise ValueError(f"duplicate snapshot for block {current.block}")
    return tuple(series)
