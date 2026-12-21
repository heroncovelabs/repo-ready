"""Detect when every registered miner's owed balance is below a dust threshold.

A payout catch-up is complete when all registered miners owe less than the
configured dust threshold. The monitor reports the crossing: the observation
where the state moves from "some miner at or above threshold" to "all below".
Standard library only; fully deterministic.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Iterable, Mapping, Optional, Tuple

STATE_NO_MINERS = "no_miners"
STATE_OWED = "owed"
STATE_CAUGHT_UP = "caught_up"

EVENT_NONE = "none"
EVENT_CROSSED_BELOW = "crossed_below"
EVENT_CROSSED_ABOVE = "crossed_above"


def _to_decimal(value: object, name: str) -> Decimal:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number, not bool")
    try:
        number = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise ValueError(f"{name} is not a number: {value!r}") from None
    if not number.is_finite():
        raise ValueError(f"{name} must be finite: {value!r}")
    return number


def _check_threshold(threshold: object) -> Decimal:
    limit = _to_decimal(threshold, "threshold")
    if limit <= 0:
        raise ValueError("threshold must be positive")
    return limit


@dataclass(frozen=True)
class CatchupReport:
    state: str
    event: str
    threshold: Decimal
    miner_count: int
    above_threshold: Tuple[str, ...]
    total_owed: Decimal

    @property
    def caught_up(self) -> bool:
        return self.state == STATE_CAUGHT_UP

    @property
    def crossed_below(self) -> bool:
        return self.event == EVENT_CROSSED_BELOW


def evaluate(
    balances: Mapping[str, object], threshold: object
) -> Tuple[str, Tuple[str, ...], Decimal]:
    """Return (state, sorted miners at/above threshold, total owed)."""
    limit = _check_threshold(threshold)
    over = []
    total = Decimal(0)
    for miner, raw in balances.items():
        owed = _to_decimal(raw, f"balance[{miner}]")
        if owed < 0:
            raise ValueError(f"balance[{miner}] must not be negative")
        total += owed
        if owed >= limit:
            over.append(str(miner))
    if not balances:
        return STATE_NO_MINERS, (), total
    return (STATE_OWED if over else STATE_CAUGHT_UP), tuple(sorted(over)), total


class PayoutCatchupMonitor:
    """Stateful monitor; feed it successive balance snapshots via observe()."""

    def __init__(self, threshold: object) -> None:
        self.threshold = _check_threshold(threshold)
        self._previous: Optional[str] = None

    def observe(self, balances: Mapping[str, object]) -> CatchupReport:
        state, over, total = evaluate(balances, self.threshold)
        prev = self._previous
        event = EVENT_NONE
        if state == STATE_CAUGHT_UP and prev != STATE_CAUGHT_UP:
            event = EVENT_CROSSED_BELOW
        elif state == STATE_OWED and prev == STATE_CAUGHT_UP:
            event = EVENT_CROSSED_ABOVE
        self._previous = state
        return CatchupReport(state, event, self.threshold, len(balances), over, total)


def first_catchup_index(
    snapshots: Iterable[Mapping[str, object]], threshold: object
) -> Optional[int]:
    """Index of the first snapshot where every miner is below threshold, else None."""
    monitor = PayoutCatchupMonitor(threshold)
    for index, snap in enumerate(snapshots):
        if monitor.observe(snap).crossed_below:
            return index
    return None
