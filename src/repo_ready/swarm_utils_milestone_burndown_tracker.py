"""Compute milestone completion and remaining estimated spend from card snapshots.

Each :class:`CardSnapshot` is one card from a ledger snapshot: an id, the
milestone it belongs to, a status and an estimated spend.  Cards whose status
is ``done`` count as complete; ``cancelled`` cards are excluded entirely; any
other status is open work.

Per milestone::

    completion_percent = done_cards / counted_cards * 100
    remaining_spend    = sum of estimated spend of open cards

Money uses :class:`decimal.Decimal` (floats and bools are rejected) and is
rounded half-up to cents; percentages are rounded half-up to two decimals.
Milestones with no counted cards report ``None`` completion.  Output is
sorted by milestone name, so results are deterministic.  Only the Python
standard library is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Iterable

__all__ = [
    "CardSnapshot",
    "MilestoneBurndown",
    "track_burndown",
    "overall_burndown",
    "render_burndown_markdown",
]

DONE = "done"
CANCELLED = "cancelled"
OPEN_STATUSES = frozenset({"todo", "in_progress", "blocked"})
VALID_STATUSES = OPEN_STATUSES | {DONE, CANCELLED}

_CENT = Decimal("0.01")


@dataclass(frozen=True)
class CardSnapshot:
    """One card in a ledger snapshot."""

    card_id: str
    milestone: str
    status: str
    estimated_spend: Decimal | int | str


@dataclass(frozen=True)
class MilestoneBurndown:
    """Burndown figures for one milestone."""

    milestone: str
    total_cards: int
    done_cards: int
    open_cards: int
    completion_percent: Decimal | None
    remaining_spend: Decimal
    total_spend: Decimal


def _money(value: object, label: str) -> Decimal:
    if isinstance(value, (bool, float)):
        raise ValueError(f"{label} must be an int, str or Decimal, not {type(value).__name__}")
    if not isinstance(value, (int, str, Decimal)):
        raise ValueError(f"{label} must be an int, str or Decimal")
    try:
        result = Decimal(value)
    except InvalidOperation:
        raise ValueError(f"{label} is not a valid number: {value!r}") from None
    if not result.is_finite():
        raise ValueError(f"{label} must be finite")
    if result < 0:
        raise ValueError(f"{label} must not be negative")
    return result


def _round(value: Decimal) -> Decimal:
    return value.quantize(_CENT, rounding=ROUND_HALF_UP)


def _validate(card: CardSnapshot) -> Decimal:
    if not isinstance(card, CardSnapshot):
        raise ValueError("cards must be CardSnapshot instances")
    for name in ("card_id", "milestone"):
        value = getattr(card, name)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty string")
    if card.status not in VALID_STATUSES:
        raise ValueError(f"unknown status {card.status!r} for card {card.card_id!r}")
    return _money(card.estimated_spend, f"estimated_spend of card {card.card_id!r}")


def _summarize(milestone: str, rows: list[tuple[str, Decimal]]) -> MilestoneBurndown:
    counted = [(s, m) for s, m in rows if s != CANCELLED]
    done = sum(1 for s, _ in counted if s == DONE)
    open_rows = [m for s, m in counted if s != DONE]
    total = len(counted)
    percent = None
    if total:
        percent = (Decimal(done) * 100 / Decimal(total)).quantize(_CENT, rounding=ROUND_HALF_UP)
    return MilestoneBurndown(
        milestone=milestone,
        total_cards=total,
        done_cards=done,
        open_cards=len(open_rows),
        completion_percent=percent,
        remaining_spend=_round(sum(open_rows, Decimal(0))),
        total_spend=_round(sum((m for _, m in counted), Decimal(0))),
    )


def _collect(cards: Iterable[CardSnapshot]) -> list[tuple[str, str, Decimal]]:
    seen: set[str] = set()
    out: list[tuple[str, str, Decimal]] = []
    for card in cards:
        spend = _validate(card)
        if card.card_id in seen:
            raise ValueError(f"duplicate card_id {card.card_id!r}")
        seen.add(card.card_id)
        out.append((card.milestone, card.status, spend))
    return out


def track_burndown(cards: Iterable[CardSnapshot]) -> list[MilestoneBurndown]:
    """Return per-milestone burndown, sorted by milestone name."""
    grouped: dict[str, list[tuple[str, Decimal]]] = {}
    for milestone, status, spend in _collect(cards):
        grouped.setdefault(milestone, []).append((status, spend))
    return [_summarize(name, grouped[name]) for name in sorted(grouped)]


def overall_burndown(cards: Iterable[CardSnapshot]) -> MilestoneBurndown:
    """Return one combined burndown across every milestone."""
    return _summarize("all", [(s, m) for _, s, m in _collect(cards)])


def render_burndown_markdown(cards: Iterable[CardSnapshot]) -> str:
    """Render a Markdown burndown table for a public repo or private repo ledger."""
    card_list = list(cards)
    lines = [
        "# Milestone burndown",
        "",
        "| Milestone | Done | Total | Completion | Remaining spend |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in track_burndown(card_list) + [overall_burndown(card_list)]:
        pct = "n/a" if row.completion_percent is None else f"{row.completion_percent}%"
        lines.append(
            f"| {row.milestone} | {row.done_cards} | {row.total_cards} | {pct} | {row.remaining_spend} |"
        )
    lines += ["", "Graded by The Ormas team", ""]
    return "\n".join(lines)
