"""Batch plans for tenant envelope-encryption key rotation.

Every tenant owns a keyring of key-encryption key (KEK) versions.  Data keys
are wrapped under one KEK version; after a rotation the newest version is the
*active* one and every data key still wrapped under an older version has to be
re-wrapped before that older version can be retired.

``plan_rotation`` takes one :class:`TenantKeyring` per tenant and returns a
:class:`RotationPlan` with:

- re-wrap batches of at most ``batch_size`` data keys, each moving keys of one
  tenant from one old version to the active version;
- per-tenant progress (data keys already under the active version versus the
  total) and retirement readiness: old versions with no wrapped data keys are
  ready to retire now, old versions fully covered by the scheduled batches are
  ready once the plan has run, and the rest stay blocked.

Tenants are processed in name order and versions in ascending order, so
identical inputs always yield identical plans.  Only the Python standard
library is used.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

__all__ = [
    "COMPLETE",
    "IN_PROGRESS",
    "SIGNATURE",
    "RewrapBatch",
    "RotationPlan",
    "TenantKeyring",
    "TenantRotationStatus",
    "format_summary",
    "plan_rotation",
]

COMPLETE = "complete"
IN_PROGRESS = "in-progress"
SIGNATURE = "The Ormas team"


def _check_count(value: object, field: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field} must be an int")
    if value < minimum:
        raise ValueError(f"{field} must be >= {minimum}, got {value}")
    return value


@dataclass(frozen=True)
class TenantKeyring:
    """Key versions of one tenant and how many data keys each one wraps.

    ``wrapped_counts`` maps a positive key version to the non-negative number
    of data keys currently wrapped under it.  ``active_version`` must appear in
    it and be the newest version.  The mapping is copied into a read-only view
    sorted by version.
    """

    tenant: str
    active_version: int
    wrapped_counts: Mapping[int, int]

    def __post_init__(self) -> None:
        if not isinstance(self.tenant, str) or not self.tenant.strip():
            raise ValueError("tenant must be a non-empty string")
        _check_count(self.active_version, "active_version", minimum=1)
        if not isinstance(self.wrapped_counts, Mapping):
            raise TypeError("wrapped_counts must be a mapping of version to count")
        for version, count in self.wrapped_counts.items():
            _check_count(version, "key version", minimum=1)
            _check_count(count, f"wrapped count for version {version}", minimum=0)
        if self.active_version not in self.wrapped_counts:
            raise ValueError(f"active_version {self.active_version} is missing from wrapped_counts")
        newest = max(self.wrapped_counts)
        if newest != self.active_version:
            raise ValueError(f"active_version {self.active_version} is older than version {newest}")
        object.__setattr__(self, "wrapped_counts", MappingProxyType(dict(sorted(self.wrapped_counts.items()))))

    @property
    def total_keys(self) -> int:
        return sum(self.wrapped_counts.values())

    @property
    def pending(self) -> tuple[tuple[int, int], ...]:
        """``(version, count)`` pairs of old versions still wrapping data keys."""
        return tuple((v, c) for v, c in self.wrapped_counts.items() if v != self.active_version and c > 0)


@dataclass(frozen=True)
class RewrapBatch:
    """One unit of re-wrap work: ``count`` data keys of one tenant and version."""

    index: int
    tenant: str
    from_version: int
    to_version: int
    count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "tenant": self.tenant,
            "from_version": self.from_version,
            "to_version": self.to_version,
            "count": self.count,
        }


@dataclass(frozen=True)
class TenantRotationStatus:
    """Re-wrap progress and retirement readiness for one tenant."""

    tenant: str
    active_version: int
    total_keys: int
    rewrapped_keys: int
    pending_keys: int
    scheduled_keys: int
    retire_ready: tuple[int, ...]
    retire_after_plan: tuple[int, ...]
    retire_blocked: tuple[int, ...]

    @property
    def state(self) -> str:
        return COMPLETE if self.pending_keys == 0 else IN_PROGRESS

    @property
    def progress_percent(self) -> float:
        """Share of data keys already under the active version; 100 when empty."""
        if self.total_keys == 0:
            return 100.0
        return round(100.0 * self.rewrapped_keys / self.total_keys, 2)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tenant": self.tenant,
            "active_version": self.active_version,
            "state": self.state,
            "total_keys": self.total_keys,
            "rewrapped_keys": self.rewrapped_keys,
            "pending_keys": self.pending_keys,
            "scheduled_keys": self.scheduled_keys,
            "progress_percent": self.progress_percent,
            "retire_ready": list(self.retire_ready),
            "retire_after_plan": list(self.retire_after_plan),
            "retire_blocked": list(self.retire_blocked),
        }


@dataclass(frozen=True)
class RotationPlan:
    """Outcome of :func:`plan_rotation`."""

    batch_size: int
    max_batches: int | None
    batches: tuple[RewrapBatch, ...]
    tenants: tuple[TenantRotationStatus, ...]

    @property
    def pending_keys(self) -> int:
        return sum(t.pending_keys for t in self.tenants)

    @property
    def scheduled_keys(self) -> int:
        return sum(b.count for b in self.batches)

    @property
    def deferred_keys(self) -> int:
        return self.pending_keys - self.scheduled_keys

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_size": self.batch_size,
            "max_batches": self.max_batches,
            "pending_keys": self.pending_keys,
            "scheduled_keys": self.scheduled_keys,
            "deferred_keys": self.deferred_keys,
            "batches": [batch.to_dict() for batch in self.batches],
            "tenants": [tenant.to_dict() for tenant in self.tenants],
        }


def plan_rotation(
    keyrings: Iterable[TenantKeyring],
    *,
    batch_size: int,
    max_batches: int | None = None,
) -> RotationPlan:
    """Plan re-wrap batches for ``keyrings`` and report retirement readiness.

    Each batch holds at most ``batch_size`` data keys.  With ``max_batches``
    set, only that many batches are scheduled and the remaining keys are
    reported as deferred.  Tenant names must be unique.
    """
    _check_count(batch_size, "batch_size", minimum=1)
    if max_batches is not None:
        _check_count(max_batches, "max_batches", minimum=0)
    rings = list(keyrings)
    seen: set[str] = set()
    for ring in rings:
        if not isinstance(ring, TenantKeyring):
            raise TypeError("keyrings must contain only TenantKeyring instances")
        if ring.tenant in seen:
            raise ValueError(f"duplicate tenant: {ring.tenant!r}")
        seen.add(ring.tenant)

    batches: list[RewrapBatch] = []
    statuses: list[TenantRotationStatus] = []
    for ring in sorted(rings, key=lambda r: r.tenant):
        scheduled: dict[int, int] = {}
        for version, count in ring.pending:
            offset = 0
            while offset < count and (max_batches is None or len(batches) < max_batches):
                size = min(batch_size, count - offset)
                batches.append(RewrapBatch(len(batches) + 1, ring.tenant, version, ring.active_version, size))
                scheduled[version] = scheduled.get(version, 0) + size
                offset += size
        old = [(v, c) for v, c in ring.wrapped_counts.items() if v != ring.active_version]
        pending_keys = sum(c for _, c in old)
        statuses.append(
            TenantRotationStatus(
                tenant=ring.tenant,
                active_version=ring.active_version,
                total_keys=ring.total_keys,
                rewrapped_keys=ring.wrapped_counts[ring.active_version],
                pending_keys=pending_keys,
                scheduled_keys=sum(scheduled.values()),
                retire_ready=tuple(v for v, c in old if c == 0),
                retire_after_plan=tuple(v for v, c in old if c > 0 and scheduled.get(v, 0) == c),
                retire_blocked=tuple(v for v, c in old if c > 0 and scheduled.get(v, 0) < c),
            )
        )
    return RotationPlan(batch_size, max_batches, tuple(batches), tuple(statuses))


def format_summary(plan: RotationPlan) -> str:
    """Render ``plan`` as a short plain-text report signed by the Ormas team."""
    if not isinstance(plan, RotationPlan):
        raise TypeError("plan must be a RotationPlan")
    lines = [
        "Envelope key rotation plan",
        f"Batches: {len(plan.batches)} (batch size {plan.batch_size})",
        f"Data keys: {plan.pending_keys} pending, {plan.scheduled_keys} scheduled, {plan.deferred_keys} deferred",
    ]
    for status in plan.tenants:
        ready = ", ".join(f"v{v}" for v in status.retire_ready) or "none"
        after = ", ".join(f"v{v}" for v in status.retire_after_plan) or "none"
        blocked = ", ".join(f"v{v}" for v in status.retire_blocked) or "none"
        lines.append(
            f"- {status.tenant} (active v{status.active_version}): {status.state}, "
            f"{status.progress_percent:g}% re-wrapped; retire now: {ready}; "
            f"after plan: {after}; blocked: {blocked}"
        )
    lines.append(f"-- {SIGNATURE}")
    return "\n".join(lines)
