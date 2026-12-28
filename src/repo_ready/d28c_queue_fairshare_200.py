"""Weighted fair-share scheduling for multi-tenant work queues (variant d28c-200).

:class:`FairShareScheduler` holds one FIFO queue per tenant and hands out jobs
so that each tenant receives service in proportion to its ``weight``.  Every
tenant also has a ``max_inflight`` cap: a tenant with that many dispatched but
not yet completed jobs is skipped until one of them is completed.

Fairness uses start-time fair queueing with exact :class:`fractions.Fraction`
arithmetic.  A dispatched job of ``cost`` advances its tenant's virtual time by
``cost / weight``; the eligible tenant with the smallest virtual time is served
next, ties broken by tenant name.  A tenant that becomes busy again does not
keep credit from its idle period.

Starvation prevention: a tenant that is eligible but passed over for
``starvation_limit`` consecutive dispatches is served next, regardless of
virtual time.  Every eligible tenant is therefore served within a bounded
number of dispatches.

All public functions validate their arguments and raise
:class:`QueueFairShareError` (a :class:`ValueError`) for wrong values, or
:class:`TypeError` for values of the wrong type.  Output ordering depends only
on the inputs, so identical input sequences always produce identical output.
Only the standard library is used.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction

__all__ = [
    "DEFAULT_STARVATION_LIMIT",
    "FairShareScheduler",
    "Job",
    "QueueFairShareError",
    "TenantConfig",
]

DEFAULT_STARVATION_LIMIT = 8


class QueueFairShareError(ValueError):
    """Raised when a tenant, job, or scheduler operation is invalid."""


def _check_name(value: object, field: str) -> str:
    if type(value) is not str:
        raise TypeError(f"{field} must be a str, not {type(value).__name__}")
    if not value or value != value.strip():
        raise QueueFairShareError(f"{field} must be non-empty and without surrounding whitespace")
    return value


def _check_positive_int(value: object, field: str) -> int:
    if type(value) is not int:
        raise TypeError(f"{field} must be an int, not {type(value).__name__}")
    if value < 1:
        raise QueueFairShareError(f"{field} must be at least 1, got {value}")
    return value


@dataclass(frozen=True)
class TenantConfig:
    """Scheduling parameters for one tenant.

    ``weight`` sets the tenant's share of service (higher means more) and
    ``max_inflight`` caps how many of its jobs may be dispatched at once.
    """

    name: str
    weight: int = 1
    max_inflight: int = 1

    def __post_init__(self) -> None:
        _check_name(self.name, "name")
        _check_positive_int(self.weight, "weight")
        _check_positive_int(self.max_inflight, "max_inflight")


@dataclass(frozen=True)
class Job:
    """A unit of work belonging to one tenant.

    ``cost`` is the amount of service the job consumes and defaults to 1.
    """

    job_id: str
    tenant: str
    cost: int = 1

    def __post_init__(self) -> None:
        _check_name(self.job_id, "job_id")
        _check_name(self.tenant, "tenant")
        _check_positive_int(self.cost, "cost")


class _TenantState:
    __slots__ = ("config", "pending", "inflight", "vtime", "skipped")

    def __init__(self, config: TenantConfig) -> None:
        self.config = config
        self.pending: deque[Job] = deque()
        self.inflight = 0
        self.vtime = Fraction(0)
        self.skipped = 0

    def eligible(self) -> bool:
        return bool(self.pending) and self.inflight < self.config.max_inflight


class FairShareScheduler:
    """Weighted fair-share dispatcher with per-tenant inflight caps.

    Typical use: :meth:`enqueue` jobs, call :meth:`next_job` to dispatch, and
    call :meth:`complete` with the job id when the work is finished.
    """

    def __init__(
        self,
        tenants: Iterable[TenantConfig],
        starvation_limit: int = DEFAULT_STARVATION_LIMIT,
    ) -> None:
        if not isinstance(tenants, Iterable) or isinstance(tenants, (str, bytes)):
            raise TypeError("tenants must be an iterable of TenantConfig")
        _check_positive_int(starvation_limit, "starvation_limit")
        self._starvation_limit = starvation_limit
        self._tenants: dict[str, _TenantState] = {}
        for config in tenants:
            if type(config) is not TenantConfig:
                raise TypeError(f"each tenant must be a TenantConfig, not {type(config).__name__}")
            if config.name in self._tenants:
                raise QueueFairShareError(f"duplicate tenant name: {config.name!r}")
            self._tenants[config.name] = _TenantState(config)
        self._seen: set[str] = set()
        self._inflight: dict[str, str] = {}
        self._clock = Fraction(0)

    @property
    def starvation_limit(self) -> int:
        return self._starvation_limit

    def enqueue(self, job: Job) -> None:
        """Add ``job`` to its tenant's queue."""
        if type(job) is not Job:
            raise TypeError(f"job must be a Job, not {type(job).__name__}")
        state = self._tenants.get(job.tenant)
        if state is None:
            raise QueueFairShareError(f"unknown tenant: {job.tenant!r}")
        if job.job_id in self._seen:
            raise QueueFairShareError(f"duplicate job_id: {job.job_id!r}")
        if not state.pending:
            # Returning from idle: no credit is banked for the idle period.
            state.vtime = max(state.vtime, self._clock)
        state.pending.append(job)
        self._seen.add(job.job_id)

    def next_job(self) -> Job | None:
        """Dispatch and return the next job, or ``None`` if nothing is eligible."""
        eligible = [
            (name, state) for name, state in sorted(self._tenants.items()) if state.eligible()
        ]
        if not eligible:
            return None
        starved = [(name, st) for name, st in eligible if st.skipped >= self._starvation_limit]
        if starved:
            name, chosen = max(starved, key=lambda item: (item[1].skipped, item[0]))
            chosen_name = name
        else:
            chosen_name, chosen = min(eligible, key=lambda item: (item[1].vtime, item[0]))

        job = chosen.pending.popleft()
        self._clock = max(self._clock, chosen.vtime)
        chosen.vtime += Fraction(job.cost, chosen.config.weight)
        chosen.inflight += 1
        chosen.skipped = 0
        self._inflight[job.job_id] = chosen_name
        for name, state in eligible:
            if name != chosen_name:
                state.skipped += 1
        for name, state in self._tenants.items():
            if not state.eligible():
                state.skipped = 0
        return job

    def complete(self, job_id: str) -> None:
        """Mark a dispatched job as finished, freeing its tenant's inflight slot."""
        _check_name(job_id, "job_id")
        tenant = self._inflight.pop(job_id, None)
        if tenant is None:
            raise QueueFairShareError(f"job is not inflight: {job_id!r}")
        self._tenants[tenant].inflight -= 1

    def pending_counts(self) -> dict[str, int]:
        """Return queued (not yet dispatched) job counts per tenant, sorted by name."""
        return {name: len(state.pending) for name, state in sorted(self._tenants.items())}

    def inflight_counts(self) -> dict[str, int]:
        """Return dispatched-but-incomplete job counts per tenant, sorted by name."""
        return {name: state.inflight for name, state in sorted(self._tenants.items())}
