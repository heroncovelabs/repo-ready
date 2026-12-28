"""Multi-tenant weighted fair-share work queue (variant d28c-210).

``FairShareQueue`` hands out work items to workers so that tenants share
dispatch capacity in proportion to their ``weight``, never hold more than
their ``max_inflight`` items at once, and cannot be starved indefinitely:

- Fairness uses weighted virtual time.  Dispatching an item of ``cost`` for a
  tenant advances that tenant's virtual time by ``cost / weight``; the eligible
  tenant with the smallest virtual time (ties broken by tenant name) is served.
  Arithmetic uses ``fractions.Fraction`` so results are exact and reproducible.
- A tenant that has been idle (no pending and no inflight items) re-joins at the
  current queue clock, so it cannot bank credit while idle and burst later.
- Starvation prevention: each time a tenant has eligible pending work but is not
  chosen, its skip counter grows.  Once it reaches ``starvation_limit`` the tenant
  is served next, ahead of the normal fair-share order.

Only the standard library is used.  Invalid arguments raise ``QueueError``
(a ``ValueError``); the message names the offending argument but never echoes
arbitrary input values.  ``fair_order`` gives a deterministic dispatch order for
a fixed set of items.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from fractions import Fraction

DEFAULT_STARVATION_LIMIT = 8


class QueueError(ValueError):
    """Raised for malformed configuration, records, or invalid queue operations."""


@dataclass(frozen=True)
class TenantSpec:
    """Scheduling parameters for one tenant.

    ``weight`` is the relative share of dispatch capacity (>= 1);
    ``max_inflight`` is the most items the tenant may have dispatched and not yet
    completed at any time (>= 1).
    """

    tenant: str
    weight: int
    max_inflight: int


@dataclass(frozen=True)
class WorkItem:
    """One unit of work belonging to a tenant.

    ``item_id`` must be unique among the items pending or inflight in a queue.
    ``cost`` (>= 1) is the amount of virtual service the item consumes.
    """

    tenant: str
    item_id: str
    cost: int = 1


@dataclass
class _TenantState:
    spec: TenantSpec
    pending: list[WorkItem] = field(default_factory=list)
    inflight: int = 0
    vtime: Fraction = Fraction(0)
    skipped: int = 0


def _require_str(value: object, name: str) -> str:
    if type(value) is not str:
        raise QueueError(f"{name} must be a str")
    if not value.strip():
        raise QueueError(f"{name} must be a non-empty string")
    return value


def _require_int(value: object, name: str, minimum: int) -> int:
    if type(value) is not int:
        raise QueueError(f"{name} must be an int")
    if value < minimum:
        raise QueueError(f"{name} must be >= {minimum}")
    return value


def validate_tenant_spec(spec: object) -> TenantSpec:
    """Return ``spec`` if it is a well-formed ``TenantSpec``; raise ``QueueError`` otherwise."""
    if not isinstance(spec, TenantSpec):
        raise QueueError("tenant spec must be a TenantSpec")
    _require_str(spec.tenant, "tenant")
    _require_int(spec.weight, "weight", 1)
    _require_int(spec.max_inflight, "max_inflight", 1)
    return spec


def validate_work_item(item: object) -> WorkItem:
    """Return ``item`` if it is a well-formed ``WorkItem``; raise ``QueueError`` otherwise."""
    if not isinstance(item, WorkItem):
        raise QueueError("work item must be a WorkItem")
    _require_str(item.tenant, "tenant")
    _require_str(item.item_id, "item_id")
    _require_int(item.cost, "cost", 1)
    return item


class FairShareQueue:
    """Weighted fair-share dispatcher with per-tenant inflight caps.

    Typical use: ``enqueue`` items, call ``dispatch`` whenever a worker is free
    (it returns ``None`` when nothing is eligible), and call ``complete`` with the
    ``item_id`` of each dispatched item when it finishes.
    """

    def __init__(
        self,
        tenants: Iterable[TenantSpec],
        *,
        starvation_limit: int = DEFAULT_STARVATION_LIMIT,
    ) -> None:
        if isinstance(tenants, (str, bytes)) or not isinstance(tenants, Iterable):
            raise QueueError("tenants must be an iterable of TenantSpec")
        _require_int(starvation_limit, "starvation_limit", 1)
        self._starvation_limit = starvation_limit
        self._tenants: dict[str, _TenantState] = {}
        for raw in tenants:
            spec = validate_tenant_spec(raw)
            if spec.tenant in self._tenants:
                raise QueueError("duplicate tenant in tenants")
            self._tenants[spec.tenant] = _TenantState(spec=spec)
        if not self._tenants:
            raise QueueError("tenants must not be empty")
        self._clock: Fraction = Fraction(0)
        self._active_ids: set[str] = set()
        self._inflight_items: dict[str, WorkItem] = {}

    @property
    def starvation_limit(self) -> int:
        return self._starvation_limit

    def pending(self, tenant: str | None = None) -> int:
        """Number of queued (not yet dispatched) items, overall or for one tenant."""
        if tenant is None:
            return sum(len(s.pending) for s in self._tenants.values())
        return len(self._state(tenant).pending)

    def inflight(self, tenant: str | None = None) -> int:
        """Number of dispatched, not yet completed items, overall or for one tenant."""
        if tenant is None:
            return len(self._inflight_items)
        return self._state(tenant).inflight

    def enqueue(self, item: WorkItem) -> None:
        """Add ``item`` to its tenant's pending queue."""
        validate_work_item(item)
        state = self._state(item.tenant)
        if item.item_id in self._active_ids:
            raise QueueError("item_id is already pending or inflight")
        if not state.pending and state.inflight == 0:
            # Re-joining after idleness: no banked credit from the idle period.
            state.vtime = max(state.vtime, self._clock)
        state.pending.append(item)
        self._active_ids.add(item.item_id)

    def dispatch(self) -> WorkItem | None:
        """Return the next item to run, or ``None`` if no tenant is eligible."""
        eligible = [
            s for s in self._tenants.values() if s.pending and s.inflight < s.spec.max_inflight
        ]
        if not eligible:
            return None
        starving = [s for s in eligible if s.skipped >= self._starvation_limit]
        if starving:
            chosen = min(starving, key=lambda s: (-s.skipped, s.spec.tenant))
        else:
            chosen = min(eligible, key=lambda s: (s.vtime, s.spec.tenant))

        item = chosen.pending.pop(0)
        self._clock = max(self._clock, chosen.vtime)
        chosen.vtime += Fraction(item.cost, chosen.spec.weight)
        chosen.inflight += 1
        chosen.skipped = 0
        for other in eligible:
            if other is not chosen:
                other.skipped += 1
        self._inflight_items[item.item_id] = item
        return item

    def complete(self, item_id: str) -> WorkItem:
        """Mark a dispatched item as finished, freeing its tenant's inflight slot."""
        _require_str(item_id, "item_id")
        item = self._inflight_items.pop(item_id, None)
        if item is None:
            raise QueueError("item_id is not inflight")
        self._active_ids.discard(item_id)
        self._tenants[item.tenant].inflight -= 1
        return item

    def _state(self, tenant: str) -> _TenantState:
        _require_str(tenant, "tenant")
        state = self._tenants.get(tenant)
        if state is None:
            raise QueueError("unknown tenant")
        return state


def fair_order(items: Iterable[WorkItem], tenants: Iterable[TenantSpec]) -> tuple[WorkItem, ...]:
    """Return the dispatch order for ``items`` when every dispatched item completes at once.

    Items are enqueued in the given order.  The result is deterministic for the
    same inputs.  Raises ``QueueError`` if any record is malformed or an
    ``item_id`` repeats.
    """
    if isinstance(items, (str, bytes)) or not isinstance(items, Iterable):
        raise QueueError("items must be an iterable of WorkItem")
    queue = FairShareQueue(tenants)
    for raw in items:
        queue.enqueue(validate_work_item(raw))
    order: list[WorkItem] = []
    while queue.pending():
        item = queue.dispatch()
        if item is None:  # pragma: no cover - unreachable with immediate completion
            raise QueueError("no eligible tenant while items remain pending")
        order.append(item)
        queue.complete(item.item_id)
    return tuple(order)
