"""Aggregate multi-endpoint HTTP health check snapshots into one status.

``aggregate_health`` takes :class:`EndpointSnapshot` records, each the result
of one HTTP health check against one endpoint of a component, and folds them
into a :class:`HealthReport`:

1. Only the latest snapshot (highest ``checked_at``) of every
   ``(component, endpoint)`` pair counts.
2. Each endpoint is graded:

   - ``down``: no HTTP response (``status_code`` is ``None``) or a status code
     outside ``200-399``;
   - ``degraded``: a ``200-399`` response slower than ``max_latency_ms``;
   - ``healthy``: a ``200-399`` response within ``max_latency_ms``.

3. Each component is ``down`` when all of its endpoints are down,
   ``degraded`` when at least one endpoint is not healthy, and ``healthy``
   otherwise.  A critical component without any snapshot is ``down``.
4. The overall status is ``down`` when a critical component is down,
   ``degraded`` when any component is not healthy, and ``healthy`` otherwise.

The report lists the degraded and down components so a public repo or private
repo dashboard can show what needs attention.  Only the Python standard
library is used and every collection is sorted, so identical inputs always
yield identical reports.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

__all__ = [
    "DEGRADED",
    "DOWN",
    "HEALTHY",
    "SIGNATURE",
    "ComponentHealth",
    "EndpointHealth",
    "EndpointSnapshot",
    "HealthReport",
    "aggregate_health",
    "format_report",
]

HEALTHY = "healthy"
DEGRADED = "degraded"
DOWN = "down"

SIGNATURE = "The Ormas team"


def _check_name(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value.strip()


def _check_number(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be a number")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{field} must be a finite non-negative number")
    return value


@dataclass(frozen=True)
class EndpointSnapshot:
    """One HTTP health check of ``endpoint`` belonging to ``component``.

    ``status_code`` is ``None`` when no response arrived (timeout, refused
    connection).  ``checked_at`` orders snapshots of the same endpoint, for
    example as epoch seconds.
    """

    component: str
    endpoint: str
    status_code: int | None
    latency_ms: float
    checked_at: float = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "component", _check_name(self.component, "component"))
        object.__setattr__(self, "endpoint", _check_name(self.endpoint, "endpoint"))
        if self.status_code is not None:
            if isinstance(self.status_code, bool) or not isinstance(self.status_code, int):
                raise TypeError("status_code must be an int or None")
            if not 100 <= self.status_code <= 599:
                raise ValueError(f"status_code must be between 100 and 599, got {self.status_code}")
        _check_number(self.latency_ms, "latency_ms")
        _check_number(self.checked_at, "checked_at")


@dataclass(frozen=True)
class EndpointHealth:
    """Graded status of one endpoint, from its latest snapshot."""

    endpoint: str
    status: str
    status_code: int | None
    latency_ms: float
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "endpoint": self.endpoint,
            "status": self.status,
            "status_code": self.status_code,
            "latency_ms": self.latency_ms,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class ComponentHealth:
    """Status of one component and its graded endpoints."""

    component: str
    status: str
    critical: bool
    endpoints: tuple[EndpointHealth, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "component": self.component,
            "status": self.status,
            "critical": self.critical,
            "endpoints": [endpoint.to_dict() for endpoint in self.endpoints],
        }


@dataclass(frozen=True)
class HealthReport:
    """Outcome of :func:`aggregate_health`."""

    status: str
    max_latency_ms: float
    components: tuple[ComponentHealth, ...]

    @property
    def degraded_components(self) -> tuple[str, ...]:
        return tuple(c.component for c in self.components if c.status == DEGRADED)

    @property
    def down_components(self) -> tuple[str, ...]:
        return tuple(c.component for c in self.components if c.status == DOWN)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "max_latency_ms": self.max_latency_ms,
            "degraded_components": list(self.degraded_components),
            "down_components": list(self.down_components),
            "components": [component.to_dict() for component in self.components],
        }


def _grade_endpoint(snapshot: EndpointSnapshot, max_latency_ms: float) -> EndpointHealth:
    code = snapshot.status_code
    if code is None:
        status, reason = DOWN, "no HTTP response"
    elif not 200 <= code <= 399:
        status, reason = DOWN, f"HTTP {code}"
    elif snapshot.latency_ms > max_latency_ms:
        status = DEGRADED
        reason = f"latency {snapshot.latency_ms:g} ms exceeds threshold {max_latency_ms:g} ms"
    else:
        status, reason = HEALTHY, f"HTTP {code} within latency threshold"
    return EndpointHealth(snapshot.endpoint, status, code, snapshot.latency_ms, reason)


def _component_status(endpoints: tuple[EndpointHealth, ...]) -> str:
    if not endpoints or all(e.status == DOWN for e in endpoints):
        return DOWN
    if any(e.status != HEALTHY for e in endpoints):
        return DEGRADED
    return HEALTHY


def aggregate_health(
    snapshots: Iterable[EndpointSnapshot],
    *,
    max_latency_ms: float,
    critical_components: Iterable[str] = (),
) -> HealthReport:
    """Fold ``snapshots`` into a single :class:`HealthReport`.

    Latency equal to ``max_latency_ms`` is acceptable.  Two snapshots of the
    same endpoint with the same ``checked_at`` are ambiguous and rejected.
    """
    _check_number(max_latency_ms, "max_latency_ms")
    if isinstance(critical_components, str):
        raise TypeError("critical_components must be an iterable of names, not a string")
    critical = {_check_name(name, "critical component") for name in critical_components}

    latest: dict[tuple[str, str], EndpointSnapshot] = {}
    for snapshot in snapshots:
        if not isinstance(snapshot, EndpointSnapshot):
            raise TypeError("snapshots must contain only EndpointSnapshot instances")
        key = (snapshot.component, snapshot.endpoint)
        previous = latest.get(key)
        if previous is not None and previous.checked_at == snapshot.checked_at:
            raise ValueError(
                f"duplicate snapshot for {snapshot.component}/{snapshot.endpoint} "
                f"at checked_at={snapshot.checked_at:g}"
            )
        if previous is None or snapshot.checked_at > previous.checked_at:
            latest[key] = snapshot
    if not latest and not critical:
        raise ValueError("at least one snapshot or critical component is required")

    by_component: dict[str, list[EndpointHealth]] = {name: [] for name in critical}
    for (component, _), snapshot in latest.items():
        by_component.setdefault(component, []).append(_grade_endpoint(snapshot, max_latency_ms))

    components: list[ComponentHealth] = []
    for name in sorted(by_component):
        endpoints = tuple(sorted(by_component[name], key=lambda e: e.endpoint))
        components.append(ComponentHealth(name, _component_status(endpoints), name in critical, endpoints))

    if any(c.critical and c.status == DOWN for c in components):
        status = DOWN
    elif any(c.status != HEALTHY for c in components):
        status = DEGRADED
    else:
        status = HEALTHY
    return HealthReport(status, max_latency_ms, tuple(components))


def format_report(report: HealthReport) -> str:
    """Render ``report`` as plain text, signed by the team."""
    lines = [f"Overall health: {report.status}"]
    for component in report.components:
        if component.status == HEALTHY:
            continue
        label = " (critical)" if component.critical else ""
        lines.append(f"- {component.component}{label}: {component.status}")
        if not component.endpoints:
            lines.append("  - no snapshots reported")
        for endpoint in component.endpoints:
            if endpoint.status != HEALTHY:
                lines.append(f"  - {endpoint.endpoint}: {endpoint.status} ({endpoint.reason})")
    if report.status == HEALTHY:
        lines.append("All components healthy.")
    lines.append("")
    lines.append(f"-- {SIGNATURE}")
    return "\n".join(lines)
