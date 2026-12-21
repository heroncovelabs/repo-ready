"""Allocate a fixed wave budget across prioritized swarm cards.

A wave has a fixed ``budget`` of integer units.  Before any card is funded a
reserve of ``reserve_percent`` of the budget (rounded up) is set aside as
headroom; only the remaining *spendable* envelope is handed out.  Each
:class:`CardRequest` asks for ``requested`` units, may declare a ``minimum``
below which a grant is useless, and may declare a hard per-card ``ceiling``.

:func:`allocate_budget_envelope` funds cards strictly in priority order
(lower ``priority`` first, ties broken by ``card_id``):

* a card is granted ``min(requested, ceiling, remaining)`` units,
* a card whose ``minimum`` no longer fits is deferred with zero units and the
  remaining envelope moves on to lower-priority cards, and
* the per-card ceiling and the spendable envelope are never exceeded, so the
  reserve is always left intact.

Everything is integer arithmetic, so results are fully deterministic.  The
allocator works the same for public repo and private repo cards alike.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

STATUS_FULL = "full"
STATUS_PARTIAL = "partial"
STATUS_DEFERRED = "deferred"


@dataclass(frozen=True)
class CardRequest:
    """One card's budget request.

    ``ceiling`` defaults to no per-card cap.  Invalid values raise
    ``TypeError`` or ``ValueError`` at construction time.
    """

    card_id: str
    priority: int
    requested: int
    minimum: int = 0
    ceiling: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.card_id, str) or not self.card_id.strip():
            raise ValueError("card_id must be a non-empty string")
        object.__setattr__(self, "card_id", self.card_id.strip())
        _require_int(self.priority, f"card {self.card_id!r} priority")
        _require_non_negative(self.requested, f"card {self.card_id!r} requested")
        _require_non_negative(self.minimum, f"card {self.card_id!r} minimum")
        if self.minimum > self.requested:
            raise ValueError(f"card {self.card_id!r} minimum exceeds requested")
        if self.ceiling is not None:
            _require_non_negative(self.ceiling, f"card {self.card_id!r} ceiling")
            if self.minimum > self.ceiling:
                raise ValueError(f"card {self.card_id!r} minimum exceeds ceiling")

    @property
    def target(self) -> int:
        """Units the card can receive at most: its request, capped by its ceiling."""
        if self.ceiling is None:
            return self.requested
        return min(self.requested, self.ceiling)


@dataclass(frozen=True)
class CardAllocation:
    """Units granted to one card and why."""

    card_id: str
    priority: int
    requested: int
    granted: int
    capped: bool
    status: str

    def to_dict(self) -> dict[str, object]:
        return {
            "card_id": self.card_id,
            "priority": self.priority,
            "requested": self.requested,
            "granted": self.granted,
            "capped": self.capped,
            "status": self.status,
        }


@dataclass(frozen=True)
class EnvelopeAllocation:
    """The funded wave: reserve, spend and per-card grants in priority order."""

    budget: int
    reserve: int
    spendable: int
    allocated: int
    unallocated: int
    allocations: tuple[CardAllocation, ...]

    @property
    def headroom(self) -> int:
        """Budget left after all grants: the reserve plus any unspent units."""
        return self.budget - self.allocated

    @property
    def deferred(self) -> tuple[str, ...]:
        return tuple(a.card_id for a in self.allocations if a.status == STATUS_DEFERRED)

    def to_dict(self) -> dict[str, object]:
        return {
            "budget": self.budget,
            "reserve": self.reserve,
            "spendable": self.spendable,
            "allocated": self.allocated,
            "unallocated": self.unallocated,
            "headroom": self.headroom,
            "deferred": list(self.deferred),
            "allocations": [a.to_dict() for a in self.allocations],
        }


def allocate_budget_envelope(
    cards: Iterable[CardRequest], *, budget: int, reserve_percent: int = 0
) -> EnvelopeAllocation:
    """Split ``budget`` across ``cards`` after holding back the reserve.

    Raises ``TypeError`` for non-``CardRequest`` items or non-integer
    arguments and ``ValueError`` for a negative budget, a reserve percent
    outside 0..100, or duplicate card ids.
    """
    _require_non_negative(budget, "budget")
    _require_int(reserve_percent, "reserve_percent")
    if not 0 <= reserve_percent <= 100:
        raise ValueError("reserve_percent must be between 0 and 100")
    ordered = sorted(_index_cards(cards), key=lambda c: (c.priority, c.card_id))

    reserve = -(-budget * reserve_percent // 100)
    spendable = budget - reserve
    remaining = spendable
    allocations: list[CardAllocation] = []
    for card in ordered:
        target = card.target
        if card.minimum > remaining:
            granted = 0
        else:
            granted = min(target, remaining)
        remaining -= granted
        allocations.append(
            CardAllocation(
                card_id=card.card_id,
                priority=card.priority,
                requested=card.requested,
                granted=granted,
                capped=target < card.requested,
                status=_status(card, granted),
            )
        )
    return EnvelopeAllocation(
        budget=budget,
        reserve=reserve,
        spendable=spendable,
        allocated=spendable - remaining,
        unallocated=remaining,
        allocations=tuple(allocations),
    )


def _status(card: CardRequest, granted: int) -> str:
    if granted == card.requested:
        return STATUS_FULL
    if granted == 0:
        return STATUS_DEFERRED
    return STATUS_PARTIAL


def _index_cards(cards: Iterable[CardRequest]) -> list[CardRequest]:
    if isinstance(cards, (str, bytes)) or not isinstance(cards, Iterable):
        raise TypeError("cards must be an iterable of CardRequest")
    seen: set[str] = set()
    result: list[CardRequest] = []
    for card in cards:
        if not isinstance(card, CardRequest):
            raise TypeError("cards must contain only CardRequest instances")
        if card.card_id in seen:
            raise ValueError(f"duplicate card id: {card.card_id!r}")
        seen.add(card.card_id)
        result.append(card)
    return result


def _require_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    return value


def _require_non_negative(value: object, name: str) -> None:
    if _require_int(value, name) < 0:
        raise ValueError(f"{name} must be non-negative")
