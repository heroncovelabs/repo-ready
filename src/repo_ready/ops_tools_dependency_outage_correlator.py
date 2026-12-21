"""Correlate simultaneous endpoint errors into dependency outages or local faults.

``correlate_errors`` takes endpoint error events plus a map of which upstream
dependencies each endpoint calls. Events are sorted and grouped into incidents:
an incident opens at its first event and absorbs every later event that starts
within ``window_s`` seconds of that opening event.

Each incident is then classified:

- ``upstream_outage``: at least ``min_endpoints`` distinct endpoints failed and
  one or more dependencies are shared by at least ``min_share`` of them (and by
  at least ``min_endpoints`` of them). The best-covered dependencies are listed
  as suspects;
- ``local_fault``: anything else, such as a single failing endpoint or several
  endpoints with no common dependency.

The same input always yields the same report: events are ordered by
``(timestamp, endpoint)``, and every tuple in the output is sorted.
``render_markdown`` turns a report into a short summary suitable for a public
repo or private repo incident note, signed by the Ormas team.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

UPSTREAM_OUTAGE = "upstream_outage"
LOCAL_FAULT = "local_fault"

DEFAULT_WINDOW_S = 60.0
DEFAULT_MIN_ENDPOINTS = 2
DEFAULT_MIN_SHARE = 0.75

SIGNATURE = "The Ormas team"


@dataclass(frozen=True)
class EndpointError:
    """One error observed on ``endpoint`` at ``timestamp`` (seconds)."""

    endpoint: str
    timestamp: float


@dataclass(frozen=True)
class Incident:
    """A group of errors that happened within one correlation window."""

    start: float
    end: float
    endpoints: tuple[str, ...]
    error_count: int
    classification: str
    suspected_dependencies: tuple[str, ...]
    share: float

    @property
    def is_upstream_outage(self) -> bool:
        return self.classification == UPSTREAM_OUTAGE


@dataclass(frozen=True)
class CorrelationReport:
    """All incidents found in an error stream, in chronological order."""

    incidents: tuple[Incident, ...]

    @property
    def upstream_outages(self) -> tuple[Incident, ...]:
        return tuple(i for i in self.incidents if i.classification == UPSTREAM_OUTAGE)

    @property
    def local_faults(self) -> tuple[Incident, ...]:
        return tuple(i for i in self.incidents if i.classification == LOCAL_FAULT)


def _require_name(value: object, what: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{what} must be a non-empty string, got {value!r}")
    return value


def _require_timestamp(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"timestamp must be a number, got {value!r}")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"timestamp must be finite and non-negative, got {value!r}")
    return float(value)


def _validate_options(window_s: float, min_endpoints: int, min_share: float) -> None:
    if isinstance(window_s, bool) or not isinstance(window_s, (int, float)):
        raise ValueError(f"window_s must be a number, got {window_s!r}")
    if not math.isfinite(window_s) or window_s <= 0:
        raise ValueError(f"window_s must be finite and positive, got {window_s!r}")
    if isinstance(min_endpoints, bool) or not isinstance(min_endpoints, int):
        raise ValueError(f"min_endpoints must be an integer, got {min_endpoints!r}")
    if min_endpoints < 2:
        raise ValueError(f"min_endpoints must be at least 2, got {min_endpoints!r}")
    if isinstance(min_share, bool) or not isinstance(min_share, (int, float)):
        raise ValueError(f"min_share must be a number, got {min_share!r}")
    if not 0 < min_share <= 1:
        raise ValueError(f"min_share must be in (0, 1], got {min_share!r}")


def _normalise_dependency_map(
    dependency_map: Mapping[str, Iterable[str]],
) -> dict[str, frozenset[str]]:
    if not isinstance(dependency_map, Mapping):
        raise ValueError("dependency_map must be a mapping of endpoint to dependencies")
    normalised: dict[str, frozenset[str]] = {}
    for endpoint, dependencies in dependency_map.items():
        _require_name(endpoint, "endpoint")
        if isinstance(dependencies, str) or not isinstance(dependencies, Iterable):
            raise ValueError(f"dependencies of {endpoint!r} must be an iterable of names")
        normalised[endpoint] = frozenset(
            _require_name(dep, f"dependency of {endpoint!r}") for dep in dependencies
        )
    return normalised


def _validate_errors(errors: Iterable[EndpointError]) -> list[EndpointError]:
    validated = []
    for error in errors:
        if not isinstance(error, EndpointError):
            raise ValueError(f"expected EndpointError, got {type(error).__name__}")
        endpoint = _require_name(error.endpoint, "endpoint")
        validated.append(EndpointError(endpoint, _require_timestamp(error.timestamp)))
    return sorted(validated, key=lambda e: (e.timestamp, e.endpoint))


def _group(errors: list[EndpointError], window_s: float) -> list[list[EndpointError]]:
    groups: list[list[EndpointError]] = []
    for error in errors:
        if groups and error.timestamp - groups[-1][0].timestamp <= window_s:
            groups[-1].append(error)
        else:
            groups.append([error])
    return groups


def _classify(
    group: list[EndpointError],
    dependencies: dict[str, frozenset[str]],
    min_endpoints: int,
    min_share: float,
) -> Incident:
    endpoints = tuple(sorted({e.endpoint for e in group}))
    counts: dict[str, int] = {}
    for endpoint in endpoints:
        for dep in dependencies.get(endpoint, frozenset()):
            counts[dep] = counts.get(dep, 0) + 1

    best = max(counts.values(), default=0)
    share = best / len(endpoints)
    is_outage = len(endpoints) >= min_endpoints and best >= min_endpoints and share >= min_share
    suspects: tuple[str, ...] = ()
    if is_outage:
        suspects = tuple(sorted(dep for dep, count in counts.items() if count == best))
    return Incident(
        start=group[0].timestamp,
        end=group[-1].timestamp,
        endpoints=endpoints,
        error_count=len(group),
        classification=UPSTREAM_OUTAGE if is_outage else LOCAL_FAULT,
        suspected_dependencies=suspects,
        share=round(share, 4) if is_outage else 0.0,
    )


def correlate_errors(
    errors: Iterable[EndpointError],
    dependency_map: Mapping[str, Iterable[str]],
    *,
    window_s: float = DEFAULT_WINDOW_S,
    min_endpoints: int = DEFAULT_MIN_ENDPOINTS,
    min_share: float = DEFAULT_MIN_SHARE,
) -> CorrelationReport:
    """Group ``errors`` into incidents and classify each one.

    ``dependency_map`` maps each endpoint to the upstream dependencies it calls;
    endpoints missing from the map are treated as having no dependencies.
    Raises ``ValueError`` on malformed events, names or options.
    """
    _validate_options(window_s, min_endpoints, min_share)
    dependencies = _normalise_dependency_map(dependency_map)
    ordered = _validate_errors(errors)
    incidents = tuple(
        _classify(group, dependencies, min_endpoints, min_share)
        for group in _group(ordered, float(window_s))
    )
    return CorrelationReport(incidents=incidents)


def render_markdown(report: CorrelationReport) -> str:
    """Render ``report`` as a deterministic Markdown incident summary."""
    lines = [
        "## Dependency outage correlation",
        "",
        f"- Incidents: {len(report.incidents)}",
        f"- Upstream outages: {len(report.upstream_outages)}",
        f"- Local faults: {len(report.local_faults)}",
        "",
    ]
    if report.incidents:
        lines += [
            "| Start | End | Classification | Endpoints | Errors | Suspected dependencies |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for incident in report.incidents:
            suspects = ", ".join(incident.suspected_dependencies) or "-"
            lines.append(
                f"| {incident.start:g} | {incident.end:g} | {incident.classification} "
                f"| {', '.join(incident.endpoints)} | {incident.error_count} | {suspects} |"
            )
    else:
        lines.append("No endpoint errors were reported.")
    lines += ["", f"_{SIGNATURE}_", ""]
    return "\n".join(lines)
