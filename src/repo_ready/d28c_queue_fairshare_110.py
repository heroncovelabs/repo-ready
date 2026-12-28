"""Multi-tenant weighted fair-share work queue (variant d28c-110).

``FairShareQueue`` decides which submitted ``WorkItem`` runs next when several
tenants compete for the same workers.  It provides:

- weighted fair sharing: each tenant's virtual time advances by
  ``cost / weight`` per dispatched item and the tenant with the smallest
  virtual time is served first, so long-run service is proportional to weight;
- per-tenant inflight caps: a tenant with ``max_inflight`` dispatched but not
  yet completed items is not eligible until one completes;
- starvation prevention: an eligible tenant passed over ``starvation_limit``
  times in a row is served before any other tenant;
- deterministic ordering: ties are broken by tenant name, then by submission
  order, so identical inputs always produce identical dispatch sequences.

All arguments are validated eagerly.  Invalid values raise ``TypeError`` when
the type is wrong and ``ValueError`` when the value is out of range or
inconsistent with the queue state.  Only the standard library is used.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from fractions import Fraction

__all__ = [
    "FairShareQueue",
    "TenantConfig",
    "WorkItem",
    "DEFAULT_STARVATION_LIMIT",
]

DEFAULT_STARVATION_LIMIT = 4


def _check_str(name: str, value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, not {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _check_int(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


@dataclass(frozen=True)
class TenantConfig:
    """Scheduling parameters for one tenant.

    ``weight`` sets the tenant's share of service (higher is more).
    ``max_inflight`` caps how many of its items may run at the same time.
    """

    name: str
    weight: int = 1
    max_inflight: int = 1

    def __post_init__(self) -> None:
        _check_str("name", self.name)
        _check_int("weight", self.weight, 1)
        _check_int("max_inflight", self.max_inflight, 1)


@dataclass(frozen=True)
class WorkItem:
    """A unit of work belonging to one tenant.

    ``cost`` is the amount of service the item consumes; it must be a positive
    integer.  ``job_id`` must be unique within a queue.
    """

    job_id: str
    tenant: str
    cost: int = 1

    def __post_init__(self) -> None:
        _check_str("job_id", self.job_id)
        _check_str("tenant", self.tenant)
        _check_int("cost", self.cost, 1)


@dataclass
class _TenantState:
    config: TenantConfig
    pending: deque[WorkItem] = field(default_factory=deque)
    inflight: int = 0
    vtime: Fraction = Fraction(0)
    skipped: int = 0

    def active(self) -> bool:
        return bool(self.pending) or self.inflight > 0

    def eligible(self) -> bool:
        return bool(self.pending) and self.inflight < self.config.max_inflight


class FairShareQueue:
    """Weighted fair-share scheduler over a fixed set of tenants.

    Typical use: ``submit`` work, call ``dispatch`` whenever a worker is free,
    and call ``complete`` with the job id when the worker finishes.
    """

    def __init__(
        self,
        tenants: Iterable[TenantConfig],
        starvation_limit: int = DEFAULT_STARVATION_LIMIT,
    ) -> None:
        _check_int("starvation_limit", starvation_limit, 1)
        if isinstance(tenants, (str, bytes)) or not isinstance(tenants, Iterable):
            raise TypeError("tenants must be an iterable of TenantConfig")
        configs = list(tenants)
        if not configs:
            raise ValueError("at least one tenant is required")
        self._starvation_limit = starvation_limit
        self._tenants: dict[str, _TenantState] = {}
        for config in configs:
            if not isinstance(config, TenantConfig):
                raise TypeError(
                    f"tenants must contain TenantConfig, not {type(config).__name__}"
                )
            if config.name in self._tenants:
                raise ValueError(f"duplicate tenant name: {config.name!r}")
            self._tenants[config.name] = _TenantState(config)
        self._seen: set[str] = set()
        self._inflight: dict[str, WorkItem] = {}
        self._vclock = Fraction(0)

    # ----------------------------------------------------------------- queries

    @property
    def starvation_limit(self) -> int:
        return self._starvation_limit

    def tenant_names(self) -> tuple[str, ...]:
        """Tenant names in sorted order."""
        return tuple(sorted(self._tenants))

    def pending_count(self, tenant: str | None = None) -> int:
        """Number of queued, not yet dispatched items (for one tenant or all)."""
        return self._count(tenant, lambda s: len(s.pending))

    def inflight_count(self, tenant: str | None = None) -> int:
        """Number of dispatched, not yet completed items (for one tenant or all)."""
        return self._count(tenant, lambda s: s.inflight)

    def service_time(self, tenant: str) -> Fraction:
        """Virtual time consumed by ``tenant`` so far (``sum(cost) / weight``)."""
        return self._state(tenant).vtime

    # --------------------------------------------------------------- mutation

    def submit(self, item: WorkItem) -> None:
        """Queue ``item``.  Its tenant must exist and its job id must be new."""
        if not isinstance(item, WorkItem):
            raise TypeError(f"item must be a WorkItem, not {type(item).__name__}")
        state = self._state(item.tenant)
        if item.job_id in self._seen:
            raise ValueError(f"duplicate job_id: {item.job_id!r}")
        if not state.active() and state.vtime < self._vclock:
            # An idle tenant must not bank credit while others were served:
            # it resumes at the system virtual clock, not at its stale value.
            state.vtime = self._vclock
        self._seen.add(item.job_id)
        state.pending.append(item)

    def dispatch(self) -> WorkItem | None:
        """Pick and start the next item, or return ``None`` if none is eligible."""
        chosen = self._choose()
        if chosen is None:
            return None
        state = self._tenants[chosen]
        item = state.pending.popleft()
        state.inflight += 1
        self._vclock = max(self._vclock, state.vtime)
        state.vtime += Fraction(item.cost, state.config.weight)
        state.skipped = 0
        for name, other in self._tenants.items():
            if name != chosen and other.eligible():
                other.skipped += 1
        self._inflight[item.job_id] = item
        return item

    def complete(self, job_id: str) -> WorkItem:
        """Mark a dispatched item as finished, freeing its tenant's inflight slot."""
        _check_str("job_id", job_id)
        item = self._inflight.pop(job_id, None)
        if item is None:
            raise ValueError(f"job_id is not inflight: {job_id!r}")
        self._tenants[item.tenant].inflight -= 1
        return item

    # ---------------------------------------------------------------- helpers

    def _state(self, tenant: str) -> _TenantState:
        _check_str("tenant", tenant)
        state = self._tenants.get(tenant)
        if state is None:
            raise ValueError(f"unknown tenant: {tenant!r}")
        return state

    def _count(self, tenant: str | None, measure) -> int:
        if tenant is None:
            return sum(measure(s) for s in self._tenants.values())
        return measure(self._state(tenant))

    def _choose(self) -> str | None:
        eligible = [(n, s) for n, s in self._tenants.items() if s.eligible()]
        if not eligible:
            return None
        starved = [
            (-s.skipped, n) for n, s in eligible if s.skipped >= self._starvation_limit
        ]
        if starved:
            starved.sort()
            return starved[0][1]
        return min(eligible, key=lambda pair: (pair[1].vtime, pair[0]))[0]
