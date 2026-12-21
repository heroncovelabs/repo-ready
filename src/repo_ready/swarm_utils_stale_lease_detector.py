"""Detect stale swarm task leases and decide whether requeueing them is safe.

A :class:`TaskLease` records which worker holds a task, when the lease was
acquired, when the worker last sent a heartbeat, how long a heartbeat keeps
the lease alive (``ttl_s``) and how many attempts the task has already used.
:func:`assess_lease` classifies one lease against an explicit ``now`` and a
:class:`LeasePolicy`:

* ``active`` -- the lease deadline (``last_heartbeat + ttl_s + grace_s``) has
  not passed yet; the holder still owns the task.
* ``stale`` -- the deadline has passed and attempts remain, so the task may be
  safely requeued for another worker.
* ``exhausted`` -- the deadline has passed but ``max_attempts`` is used up;
  the task must not be requeued automatically.
* ``clock_skew`` -- the heartbeat lies further in the future than
  ``skew_tolerance_s`` allows; the timestamps cannot be trusted, so the task
  is never requeued.

:func:`detect_stale_leases` assesses a whole batch and returns a
:class:`StaleLeaseReport` ordered by ``task_id``.  Nothing reads the system
clock, so the result depends only on the inputs.  Invalid input raises
:class:`StaleLeaseError`.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum


class StaleLeaseError(ValueError):
    """Raised for malformed leases, policies or lease batches."""


class LeaseStatus(str, Enum):
    ACTIVE = "active"
    STALE = "stale"
    EXHAUSTED = "exhausted"
    CLOCK_SKEW = "clock_skew"


@dataclass(frozen=True)
class LeasePolicy:
    """Thresholds applied when assessing leases.

    ``grace_s`` extends every lease past its TTL to absorb late heartbeats,
    ``max_attempts`` caps how many times a task may be leased in total and
    ``skew_tolerance_s`` bounds how far a heartbeat may sit ahead of ``now``.
    """

    grace_s: float = 0.0
    max_attempts: int = 3
    skew_tolerance_s: float = 0.0

    def __post_init__(self) -> None:
        _require_non_negative("grace_s", self.grace_s)
        _require_non_negative("skew_tolerance_s", self.skew_tolerance_s)
        _require_positive_int("max_attempts", self.max_attempts)


@dataclass(frozen=True)
class TaskLease:
    """One worker's lease on a task, with timestamps in seconds."""

    task_id: str
    holder: str
    acquired_at: float
    last_heartbeat: float
    ttl_s: float
    attempt: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.task_id, str) or not self.task_id.strip():
            raise StaleLeaseError("task_id must be a non-empty string")
        prefix = f"lease {self.task_id!r}"
        if not isinstance(self.holder, str) or not self.holder.strip():
            raise StaleLeaseError(f"{prefix}: holder must be a non-empty string")
        _require_non_negative("acquired_at", self.acquired_at, prefix)
        _require_non_negative("last_heartbeat", self.last_heartbeat, prefix)
        _require_non_negative("ttl_s", self.ttl_s, prefix)
        if self.ttl_s == 0:
            raise StaleLeaseError(f"{prefix}: ttl_s must be positive")
        _require_positive_int("attempt", self.attempt, prefix)
        if self.last_heartbeat < self.acquired_at:
            raise StaleLeaseError(
                f"{prefix}: last_heartbeat precedes acquired_at"
            )


@dataclass(frozen=True)
class LeaseAssessment:
    """Outcome of assessing one lease at a given ``now``."""

    task_id: str
    holder: str
    status: LeaseStatus
    idle_s: float
    deadline: float
    attempt: int
    reason: str

    @property
    def requeue_eligible(self) -> bool:
        return self.status is LeaseStatus.STALE

    def to_dict(self) -> dict[str, object]:
        return {
            "attempt": self.attempt,
            "deadline": self.deadline,
            "holder": self.holder,
            "idle_s": self.idle_s,
            "reason": self.reason,
            "requeue_eligible": self.requeue_eligible,
            "status": self.status.value,
            "task_id": self.task_id,
        }


@dataclass(frozen=True)
class StaleLeaseReport:
    """Assessments for a batch of leases, ordered by ``task_id``."""

    now: float
    assessments: tuple[LeaseAssessment, ...]

    def with_status(self, status: LeaseStatus) -> tuple[LeaseAssessment, ...]:
        return tuple(item for item in self.assessments if item.status is status)

    @property
    def requeue_task_ids(self) -> tuple[str, ...]:
        """Task ids that may be safely handed to another worker."""
        return tuple(item.task_id for item in self.assessments if item.requeue_eligible)

    @property
    def counts(self) -> dict[str, int]:
        return {
            status.value: len(self.with_status(status)) for status in LeaseStatus
        }

    def to_dict(self) -> dict[str, object]:
        return {
            "assessments": [item.to_dict() for item in self.assessments],
            "counts": self.counts,
            "now": self.now,
            "requeue_task_ids": list(self.requeue_task_ids),
        }


def assess_lease(
    lease: TaskLease, now: float, policy: LeasePolicy | None = None
) -> LeaseAssessment:
    """Classify ``lease`` at time ``now`` under ``policy`` (defaults if omitted)."""
    if not isinstance(lease, TaskLease):
        raise StaleLeaseError(f"expected TaskLease, got {type(lease).__name__}")
    _require_non_negative("now", now)
    policy = _check_policy(policy)

    idle_s = now - lease.last_heartbeat
    deadline = lease.last_heartbeat + lease.ttl_s + policy.grace_s
    if -idle_s > policy.skew_tolerance_s:
        status = LeaseStatus.CLOCK_SKEW
        reason = (
            f"heartbeat is {-idle_s:g}s ahead of now, beyond the"
            f" {policy.skew_tolerance_s:g}s skew tolerance; not safe to requeue"
        )
    elif now <= deadline:
        status = LeaseStatus.ACTIVE
        reason = f"lease held by {lease.holder!r} until {deadline:g}"
    elif lease.attempt < policy.max_attempts:
        status = LeaseStatus.STALE
        reason = (
            f"no heartbeat for {idle_s:g}s (deadline {deadline:g});"
            f" attempt {lease.attempt} of {policy.max_attempts}, safe to requeue"
        )
    else:
        status = LeaseStatus.EXHAUSTED
        reason = (
            f"no heartbeat for {idle_s:g}s (deadline {deadline:g});"
            f" all {policy.max_attempts} attempts used, not requeued"
        )
    return LeaseAssessment(
        task_id=lease.task_id,
        holder=lease.holder,
        status=status,
        idle_s=idle_s,
        deadline=deadline,
        attempt=lease.attempt,
        reason=reason,
    )


def detect_stale_leases(
    leases: Iterable[TaskLease], now: float, policy: LeasePolicy | None = None
) -> StaleLeaseReport:
    """Assess every lease at ``now`` and return a report sorted by ``task_id``.

    Raises :class:`StaleLeaseError` for non-:class:`TaskLease` items, duplicate
    task ids, an invalid ``now`` or an invalid ``policy``.  An empty batch
    yields an empty report.
    """
    _require_non_negative("now", now)
    policy = _check_policy(policy)
    by_id: dict[str, TaskLease] = {}
    for lease in leases:
        if not isinstance(lease, TaskLease):
            raise StaleLeaseError(f"expected TaskLease, got {type(lease).__name__}")
        if lease.task_id in by_id:
            raise StaleLeaseError(f"duplicate task id: {lease.task_id!r}")
        by_id[lease.task_id] = lease
    assessments = tuple(
        assess_lease(by_id[task_id], now, policy) for task_id in sorted(by_id)
    )
    return StaleLeaseReport(now=now, assessments=assessments)


def _check_policy(policy: LeasePolicy | None) -> LeasePolicy:
    if policy is None:
        return LeasePolicy()
    if not isinstance(policy, LeasePolicy):
        raise StaleLeaseError(f"expected LeasePolicy, got {type(policy).__name__}")
    return policy


def _require_non_negative(name: str, value: object, prefix: str = "") -> None:
    label = f"{prefix}: {name}" if prefix else name
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise StaleLeaseError(f"{label} must be a finite non-negative number")


def _require_positive_int(name: str, value: object, prefix: str = "") -> None:
    label = f"{prefix}: {name}" if prefix else name
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise StaleLeaseError(f"{label} must be a positive integer")
