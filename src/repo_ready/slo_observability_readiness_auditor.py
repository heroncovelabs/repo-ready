"""Audit a service manifest against observability readiness rules.

Pure standard library.  :func:`auditObservabilityReadiness` takes a manifest
mapping that describes either one service or, under a ``services`` key, a
list of services.  Each service is a mapping with:

- ``name``: the service name, optional (defaults to ``service`` for a
  single-service manifest and ``services[<index>]`` for list entries);
- ``metrics``: a mapping with ``path`` (absolute URL path such as
  ``/metrics``) and an optional ``port``;
- ``health``: a mapping with ``path`` and an optional ``port``,
  ``interval_seconds`` and ``timeout_seconds``; the timeout must be shorter
  than the interval when both are given;
- ``alerts``: a non-empty list of mappings, each with a ``metric`` name, a
  finite numeric ``threshold`` and an optional ``comparison`` (one of
  :data:`COMPARISONS`).

Every rule violation becomes an :class:`ObservabilityGap`.  Gaps are sorted by
service name, then rule in :data:`RULES` order, then their position in the
manifest, so identical manifests always yield identical reports.  A manifest
that is not a mapping, a ``services`` value that is not a list, or a service
entry that is not a mapping raises :class:`TypeError`; everything else is
reported as a gap rather than raised.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

__all__ = [
    "COMPARISONS",
    "DUPLICATE_ALERT",
    "INVALID_ALERT_THRESHOLD",
    "INVALID_HEALTH_PROBE",
    "INVALID_METRICS_ENDPOINT",
    "MISSING_ALERT_THRESHOLDS",
    "MISSING_HEALTH_PROBE",
    "MISSING_METRICS_ENDPOINT",
    "RULES",
    "ObservabilityGap",
    "auditObservabilityReadiness",
]

#: Rules, in report order.
MISSING_METRICS_ENDPOINT = "missing_metrics_endpoint"
INVALID_METRICS_ENDPOINT = "invalid_metrics_endpoint"
MISSING_HEALTH_PROBE = "missing_health_probe"
INVALID_HEALTH_PROBE = "invalid_health_probe"
MISSING_ALERT_THRESHOLDS = "missing_alert_thresholds"
INVALID_ALERT_THRESHOLD = "invalid_alert_threshold"
DUPLICATE_ALERT = "duplicate_alert"
RULES: tuple[str, ...] = (
    MISSING_METRICS_ENDPOINT,
    INVALID_METRICS_ENDPOINT,
    MISSING_HEALTH_PROBE,
    INVALID_HEALTH_PROBE,
    MISSING_ALERT_THRESHOLDS,
    INVALID_ALERT_THRESHOLD,
    DUPLICATE_ALERT,
)
_RULE_ORDER = {rule: index for index, rule in enumerate(RULES)}

#: Duplicate alerts are noise rather than blind spots, so they only warn.
_WARNING_RULES = frozenset({DUPLICATE_ALERT})

COMPARISONS: tuple[str, ...] = (">", ">=", "<", "<=")


@dataclass(frozen=True)
class ObservabilityGap:
    """One readiness gap: ``rule`` broken by ``service`` at manifest ``field``."""

    service: str
    rule: str
    field: str
    severity: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_blank(value: object) -> bool:
    return not isinstance(value, str) or not value.strip()


class _Collector:
    def __init__(self, service: str) -> None:
        self.service = service
        self.gaps: list[ObservabilityGap] = []

    def add(self, rule: str, field: str, message: str) -> None:
        severity = "warning" if rule in _WARNING_RULES else "error"
        self.gaps.append(ObservabilityGap(self.service, rule, field, severity, message))


def _check_endpoint(
    gaps: _Collector, endpoint: object, field: str, missing_rule: str, invalid_rule: str
) -> Mapping[Any, Any] | None:
    """Check the shared ``path``/``port`` shape; return the mapping if present."""
    if endpoint is None:
        gaps.add(missing_rule, field, f"{field} is not declared")
        return None
    if not isinstance(endpoint, Mapping):
        gaps.add(invalid_rule, field, f"{field} must be a mapping")
        return None
    path = endpoint.get("path")
    if _is_blank(path):
        gaps.add(invalid_rule, f"{field}.path", f"{field}.path must be a non-empty string")
    elif not path.startswith("/"):
        gaps.add(invalid_rule, f"{field}.path", f"{field}.path must start with '/', got {path!r}")
    port = endpoint.get("port")
    if port is not None and not (
        isinstance(port, int) and not isinstance(port, bool) and 1 <= port <= 65535
    ):
        gaps.add(invalid_rule, f"{field}.port", f"{field}.port must be an integer in 1-65535")
    return endpoint


def _check_health(gaps: _Collector, health: object) -> None:
    probe = _check_endpoint(gaps, health, "health", MISSING_HEALTH_PROBE, INVALID_HEALTH_PROBE)
    if probe is None:
        return
    timings: dict[str, float] = {}
    for key in ("interval_seconds", "timeout_seconds"):
        value = probe.get(key)
        if value is None:
            continue
        if _is_number(value) and value > 0:
            timings[key] = value
        else:
            gaps.add(INVALID_HEALTH_PROBE, f"health.{key}", f"health.{key} must be a positive number")
    if len(timings) == 2 and timings["timeout_seconds"] >= timings["interval_seconds"]:
        gaps.add(
            INVALID_HEALTH_PROBE,
            "health.timeout_seconds",
            "health.timeout_seconds must be shorter than health.interval_seconds",
        )


def _check_alerts(gaps: _Collector, alerts: object) -> None:
    if alerts is None or (isinstance(alerts, list) and not alerts):
        gaps.add(MISSING_ALERT_THRESHOLDS, "alerts", "alerts declares no thresholds")
        return
    if not isinstance(alerts, list):
        gaps.add(INVALID_ALERT_THRESHOLD, "alerts", "alerts must be a list")
        return
    seen: set[tuple[str, str]] = set()
    for index, alert in enumerate(alerts):
        field = f"alerts[{index}]"
        if not isinstance(alert, Mapping):
            gaps.add(INVALID_ALERT_THRESHOLD, field, f"{field} must be a mapping")
            continue
        metric = alert.get("metric")
        if _is_blank(metric):
            gaps.add(INVALID_ALERT_THRESHOLD, f"{field}.metric", f"{field}.metric must be a non-empty string")
            metric = None
        if not _is_number(alert.get("threshold")):
            gaps.add(
                INVALID_ALERT_THRESHOLD,
                f"{field}.threshold",
                f"{field}.threshold must be a finite number",
            )
        comparison = alert.get("comparison", ">")
        if comparison not in COMPARISONS:
            gaps.add(
                INVALID_ALERT_THRESHOLD,
                f"{field}.comparison",
                f"{field}.comparison must be one of {', '.join(COMPARISONS)}",
            )
        if metric is None:
            continue
        key = (metric.strip(), str(comparison))
        if key in seen:
            gaps.add(
                DUPLICATE_ALERT,
                field,
                f"{field} repeats the {key[1]} alert on metric {key[0]!r}",
            )
        seen.add(key)


def _audit_service(service: object, default_name: str) -> list[ObservabilityGap]:
    if not isinstance(service, Mapping):
        raise TypeError(f"{default_name} must be a mapping, got {type(service).__name__}")
    name = service.get("name")
    gaps = _Collector(default_name if _is_blank(name) else name.strip())
    _check_endpoint(
        gaps, service.get("metrics"), "metrics", MISSING_METRICS_ENDPOINT, INVALID_METRICS_ENDPOINT
    )
    _check_health(gaps, service.get("health"))
    _check_alerts(gaps, service.get("alerts"))
    return gaps.gaps


def auditObservabilityReadiness(manifest: Mapping[str, Any]) -> list[ObservabilityGap]:
    """Return the sorted observability gaps of every service in ``manifest``.

    An empty list means every service exposes a metrics endpoint, a health
    probe and at least one well-formed alert threshold.

    Raises:
        TypeError: When ``manifest`` is not a mapping, its ``services``
            value is not a list, or a service entry is not a mapping.
    """
    if not isinstance(manifest, Mapping):
        raise TypeError(f"manifest must be a mapping, got {type(manifest).__name__}")
    if "services" in manifest:
        services = manifest["services"]
        if not isinstance(services, list):
            raise TypeError(f"manifest services must be a list, got {type(services).__name__}")
        gaps = [
            gap
            for index, service in enumerate(services)
            for gap in _audit_service(service, f"services[{index}]")
        ]
    else:
        gaps = _audit_service(manifest, "service")
    # The sort is stable, so gaps of one rule keep their manifest order.
    return sorted(gaps, key=lambda gap: (gap.service, _RULE_ORDER[gap.rule]))
