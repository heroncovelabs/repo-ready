"""Multi-tenant weighted fair-share work queue (variant d28c-120).

:class:`FairShareQueue` hands out work items from several tenants in a
deterministic order:

* **Weighted fair share.** Each tenant has a weight. Every dispatched item
  charges ``cost / weight`` to its tenant's virtual time, and the next item
  comes from the eligible tenant with the smallest virtual time. Over time the
  dispatched cost of each tenant is proportional to its weight. A tenant that
  becomes backlogged again is not credited for the time it was idle: its virtual
  time is raised to the virtual clock (the virtual time of the last dispatch).
* **Inflight caps.** A tenant may hold at most ``max_inflight`` dispatched items
  that have not been :meth:`FairShareQueue.complete` d. A tenant at its cap is
  not eligible until one of its items completes.
* **Starvation prevention.** Each time a tenant is eligible but another tenant
  is dispatched, its skip counter grows. Once a tenant has been skipped
  ``starvation_limit`` times in a row it is dispatched ahead of the fair-share
  choice (largest skip count first, then tenant id), and its counter resets.

Ties are broken by tenant id and, within a tenant, by enqueue order, so the same
calls always produce the same sequence. Only the Python standard library is
used.

Invalid arguments raise :class:`TypeError` when the type is wrong and
:class:`QueueFairShareError` (a :class:`ValueError`) when the value or the
queue state is wrong.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from typing import Final

__all__ = [
    "DEFAULT_STARVATION_LIMIT",
    "Dispatch",
    "FairShareQueue",
    "QueueFairShareError",
    "TenantSpec",
    "WorkItem",
]

DEFAULT_STARVATION_LIMIT: Final[int] = 8


class QueueFairShareError(ValueError):
    """Raised for invalid tenants, items, or queue operations."""


def _check_id(value: object, field: str) -> str:
    if type(value) is not str:
        raise TypeError(f"{field} must be a str, got {type(value).__name__}")
    if not value or value != value.strip():
        raise QueueFairShareError(f"{field} must be a non-empty string without surrounding whitespace")
    return value


def _check_positive_int(value: object, field: str) -> int:
    if type(value) is not int:
        raise TypeError(f"{field} must be an int, got {type(value).__name__}")
    if value < 1:
        raise QueueFairShareError(f"{field} must be >= 1, got {value}")
    return value


@dataclass(frozen=True)
class TenantSpec:
    """A tenant with a fair-share ``weight`` and an inflight cap ``max_inflight``."""

    tenant_id: str
    weight: int = 1
    max_inflight: int = 1

    def __post_init__(self) -> None:
        _check_id(self.tenant_id, "tenant_id")
        _check_positive_int(self.weight, "weight")
        _check_positive_int(self.max_inflight, "max_inflight")


@dataclass(frozen=True)
class WorkItem:
    """A unit of work owned by ``tenant_id`` that costs ``cost`` (>= 1) units."""

    item_id: str
    tenant_id: str
    cost: int = 1

    def __post_init__(self) -> None:
        _check_id(self.item_id, "item_id")
        _check_id(self.tenant_id, "tenant_id")
        _check_positive_int(self.cost, "cost")


@dataclass(frozen=True)
class Dispatch:
    """A dispatched item. ``sequence`` counts dispatches from 0 in order."""

    sequence: int
    item_id: str
    tenant_id: str
    cost: int


class FairShareQueue:
    """Deterministic weighted fair-share queue with inflight caps.

    Build the queue with the tenants that may submit work, then :meth:`enqueue`
    items, :meth:`dispatch` them and :meth:`complete` them when finished.
    """

    def __init__(
        self,
        tenants: Iterable[TenantSpec],
        starvation_limit: int = DEFAULT_STARVATION_LIMIT,
    ) -> None:
        if isinstance(tenants, (str, bytes)) or not isinstance(tenants, Iterable):
            raise TypeError("tenants must be an iterable of TenantSpec")
        specs = list(tenants)
        if not specs:
            raise QueueFairShareError("at least one tenant is required")
        self._starvation_limit = _check_positive_int(starvation_limit, "starvation_limit")

        self._tenants: dict[str, TenantSpec] = {}
        for spec in specs:
            if type(spec) is not TenantSpec:
                raise TypeError(f"tenants must contain TenantSpec, got {type(spec).__name__}")
            if spec.tenant_id in self._tenants:
                raise QueueFairShareError(f"duplicate tenant_id: {spec.tenant_id!r}")
            self._tenants[spec.tenant_id] = spec

        self._order: tuple[str, ...] = tuple(sorted(self._tenants))
        self._pending: dict[str, deque[WorkItem]] = {t: deque() for t in self._order}
        self._inflight: dict[str, int] = dict.fromkeys(self._order, 0)
        self._skips: dict[str, int] = dict.fromkeys(self._order, 0)
        self._vtime: dict[str, Fraction] = dict.fromkeys(self._order, Fraction(0))
        self._clock: Fraction = Fraction(0)
        self._running: dict[str, WorkItem] = {}
        self._known_ids: set[str] = set()
        self._sequence = 0

    # ----- public API -------------------------------------------------

    def enqueue(self, item: WorkItem) -> None:
        """Add ``item`` to its tenant's FIFO. Item ids must be unique."""
        if type(item) is not WorkItem:
            raise TypeError(f"item must be a WorkItem, got {type(item).__name__}")
        if item.tenant_id not in self._tenants:
            raise QueueFairShareError(f"unknown tenant_id: {item.tenant_id!r}")
        if item.item_id in self._known_ids:
            raise QueueFairShareError(f"duplicate item_id: {item.item_id!r}")
        tenant = item.tenant_id
        if not self._pending[tenant]:
            # Re-activated tenants do not bank credit from their idle time.
            self._vtime[tenant] = max(self._vtime[tenant], self._clock)
        self._known_ids.add(item.item_id)
        self._pending[tenant].append(item)

    def dispatch(self) -> Dispatch | None:
        """Start the next item, or return ``None`` if no tenant is eligible.

        A tenant is eligible when it has pending items and is below its
        inflight cap.
        """
        eligible = [
            t for t in self._order if self._pending[t] and self._inflight[t] < self._tenants[t].max_inflight
        ]
        if not eligible:
            return None

        starved = [t for t in eligible if self._skips[t] >= self._starvation_limit]
        if starved:
            chosen = min(starved, key=lambda t: (-self._skips[t], t))
        else:
            chosen = min(eligible, key=lambda t: (self._vtime[t], t))

        item = self._pending[chosen].popleft()
        spec = self._tenants[chosen]
        self._clock = self._vtime[chosen]
        self._vtime[chosen] += Fraction(item.cost, spec.weight)
        self._inflight[chosen] += 1
        self._running[item.item_id] = item
        for other in eligible:
            if other == chosen:
                self._skips[other] = 0
            else:
                self._skips[other] += 1

        result = Dispatch(self._sequence, item.item_id, chosen, item.cost)
        self._sequence += 1
        return result

    def complete(self, item_id: str) -> None:
        """Mark a dispatched item as finished, freeing its tenant's inflight slot."""
        _check_id(item_id, "item_id")
        item = self._running.pop(item_id, None)
        if item is None:
            raise QueueFairShareError(f"item is not inflight: {item_id!r}")
        self._inflight[item.tenant_id] -= 1

    def pending_count(self, tenant_id: str | None = None) -> int:
        """Number of queued, not yet dispatched items (for one tenant or all)."""
        if tenant_id is None:
            return sum(len(q) for q in self._pending.values())
        return len(self._pending[self._known_tenant(tenant_id)])

    def inflight_count(self, tenant_id: str | None = None) -> int:
        """Number of dispatched, not yet completed items (for one tenant or all)."""
        if tenant_id is None:
            return sum(self._inflight.values())
        return self._inflight[self._known_tenant(tenant_id)]

    # ----- helpers ----------------------------------------------------

    def _known_tenant(self, tenant_id: object) -> str:
        _check_id(tenant_id, "tenant_id")
        if tenant_id not in self._tenants:
            raise QueueFairShareError(f"unknown tenant_id: {tenant_id!r}")
        return tenant_id  # type: ignore[return-value]
