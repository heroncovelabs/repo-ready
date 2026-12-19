"""Score how ready a legacy runtime migration plan is to execute.

Pure standard library.  :func:`score_migration_readiness` takes a structured
inventory mapping with three optional collections: ``services``,
``deprecated_runtimes`` and ``rollback_hooks``.  Unknown keys are ignored.

``services``
    One mapping per service.  Required: a non-empty, unique ``name``.
    Optional fields:

    - ``runtime`` / ``target_runtime``: the runtime being left and the one it
      moves to (strings, or ``None``);
    - ``owner``: the service's accountable owner (string, or ``None``);
    - ``depends_on``: names of other services this one waits on;
    - ``criticality``: ``"critical"``, ``"high"``, ``"medium"`` or ``"low"``
      (default ``"medium"``), which sets the service's weight in the overall
      score (:data:`CRITICALITY_WEIGHTS`);
    - ``weight``: explicit positive weight overriding ``criticality``;
    - ``characterization_tests``: ``True`` for full behavioural coverage, a
      finite number from ``0.0`` to ``1.0`` for partial coverage, or ``False``;
    - ``breaking_changes``: a boolean, a non-negative count, or a sequence
      whose length counts the changes that remove or rename an interface;
    - ``api_compatibility_check``: ``True`` when a compatibility gate
      verifies every breaking change (default ``False``);
    - ``traffic_drained``: ``True``, or the percentage ``0``-``100`` already
      moved off the legacy runtime;
    - ``owners_signed_off``: ``True``, or the auditor names that are checked
      against ``required_signoffs`` (default: the service ``owner`` when set,
      otherwise the auditor name ``"auditor"``);
    - ``scheduled_window``: ``True`` when a maintenance window is booked;
    - ``rollback``: a mapping with ``hook`` (boolean) and ``tested``
      (boolean), or a boolean for the hook alone; ``rollback_hook`` and
      ``rollback_tested`` are the flat equivalents.

``deprecated_runtimes``
    One mapping per tracked legacy runtime: a non-empty, unique ``name`` and
    optional ``eol_date`` (ISO date ``YYYY-MM-DD``), ``migrated`` (boolean)
    and ``services`` (names of the services still running it).  A runtime
    that names services and is not ``migrated`` is reported ``active``.

``rollback_hooks``
    One mapping per rollback hook: a non-empty, unique ``name`` and the
    ``service`` it restores, plus optional ``tested`` (boolean, default
    ``False``).  A hook whose ``hook`` field is explicitly ``False`` is
    ignored, and all hooks for a service do not override an explicit
    ``rollback.hook: false`` on the service itself.

Each service is scored out of 100 from six checks listed in
:data:`CHECK_WEIGHTS`:

- ``characterization_tests`` (20): coverage fraction times 20;
- ``api_compatibility`` (15): 15 when there are no breaking changes or the
  compatibility check covers them, else 0;
- ``rollback`` (20): 20 when the hook is tested, 10 for an untested hook,
  0 without a hook;
- ``traffic_drain`` (15): drained fraction times 15;
- ``owners_signed_off`` (20): signed-off fraction times 20;
- ``scheduled_window`` (10): 10 when a window is booked, else 0.

The service ``score`` is the sum rounded to one decimal and ``grade`` is its
letter from :func:`letter_grade` (A 90+, B 80+, C 70+, D 60+, F below 60).
A service is *blocked* when any check falls short of its full points, or when
it depends, directly or transitively, on a blocked service.  Every shortfall
becomes a :class:`BlockingGap`, rated in :data:`SEVERITIES`:

- ``critical``: no rollback hook, or breaking changes without an API
  compatibility check;
- ``high``: characterization coverage below full, no owner signoff, no traffic
  drained, partial characterization coverage, or a blocked dependency;
- ``medium``: an untested rollback hook, a non-zero canary still draining
  (partial traffic drain), or no API compatibility check recorded when there
  are no breaking changes;
- ``low``: no scheduled migration window.

Gaps are ordered by severity (critical first), then service name, then check
name in :data:`CHECK_ORDER` order (``depends_on`` last).  The report's overall
``score`` is the weight-averaged service score rounded to one decimal and
clamped to 0-100, ``grade`` its letter, and ``ready`` is true when there is
at least one service, no blocking gap, and no active deprecated runtime.  An
inventory with no services scores ``0.0`` (grade ``F``) and is not ready.

Malformed input raises ``TypeError`` when ``inventory`` is not a mapping or a
field has the wrong type, and ``ValueError`` for duplicate or unknown names,
unknown dependencies, invalid dates and out-of-range numbers.  Output depends
only on inventory contents, never on input order, and holds no timestamps.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Any

__all__ = [
    "CHECK_ORDER",
    "CHECK_WEIGHTS",
    "CRITICALITY_WEIGHTS",
    "GRADE_THRESHOLDS",
    "SEVERITIES",
    "BlockingGap",
    "MigrationReadinessReport",
    "ServiceReadiness",
    "letter_grade",
    "score_migration_readiness",
]

#: Points each per-service check contributes; together they total 100.
CHECK_WEIGHTS: dict[str, float] = {
    "characterization_tests": 20.0,
    "api_compatibility": 15.0,
    "rollback": 20.0,
    "traffic_drain": 15.0,
    "owners_signed_off": 20.0,
    "scheduled_window": 10.0,
}
#: Check order, used to break ties between gaps of equal severity.
CHECK_ORDER: tuple[str, ...] = (*CHECK_WEIGHTS, "depends_on")
_CHECK_INDEX = {check: index for index, check in enumerate(CHECK_ORDER)}

#: Default weight of a service by criticality label.
CRITICALITY_WEIGHTS: dict[str, float] = {
    "critical": 4.0,
    "high": 3.0,
    "medium": 2.0,
    "low": 1.0,
}
DEFAULT_CRITICALITY = "medium"

GRADE_THRESHOLDS: tuple[tuple[float, str], ...] = (
    (90.0, "A"),
    (80.0, "B"),
    (70.0, "C"),
    (60.0, "D"),
)

#: Blocking gap severities, most severe first.
SEVERITIES: tuple[str, ...] = ("critical", "high", "medium", "low")
_SEVERITY_RANK = {severity: rank for rank, severity in enumerate(SEVERITIES)}

_REMEDIATION = {
    "characterization_tests": (
        "add characterization tests for the legacy runtime and keep them passing "
        "on the target runtime before switching"
    ),
    "api_compatibility": (
        "run an API compatibility check against the target runtime and resolve "
        "or re-verify every breaking change"
    ),
    "rollback": "define and rehearse a rollback hook that restores the previous runtime",
    "traffic_drain": "move the remaining traffic off the legacy runtime before cutover",
    "owners_signed_off": "collect signoff from every required owner",
    "scheduled_window": "schedule a maintenance window for the cutover",
    "depends_on": "unblock the dependency first or migrate the services in the same wave",
}


def letter_grade(score: float) -> str:
    """Map a 0-100 ``score`` to a letter grade A-F."""
    for threshold, grade in GRADE_THRESHOLDS:
        if score >= threshold:
            return grade
    return "F"


@dataclass(frozen=True)
class BlockingGap:
    """One reason a service is not ready to migrate."""

    service: str
    check: str
    severity: str
    message: str
    remediation: str

    def to_dict(self) -> dict[str, str]:
        return {
            "service": self.service,
            "check": self.check,
            "severity": self.severity,
            "message": self.message,
            "remediation": self.remediation,
        }


@dataclass(frozen=True)
class ServiceReadiness:
    """Readiness of one service before its runtime migration.

    ``checks`` maps every check name to the points it earned; ``gaps`` holds
    the service's own blocking gaps plus any inherited ``depends_on`` gap.
    """

    name: str
    runtime: str | None
    target_runtime: str | None
    criticality: str
    weight: float
    score: float
    grade: str
    ready: bool
    blocked: bool
    blocking_checks: tuple[str, ...]
    checks: dict[str, float] = field(hash=False)
    gaps: tuple[BlockingGap, ...] = field(default=(), compare=False, hash=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "runtime": self.runtime,
            "target_runtime": self.target_runtime,
            "criticality": self.criticality,
            "weight": self.weight,
            "score": self.score,
            "grade": self.grade,
            "ready": self.ready,
            "blocked": self.blocked,
            "blocking_checks": list(self.blocking_checks),
            "checks": {check: round(self.checks[check], 2) for check in CHECK_WEIGHTS},
            "gaps": [gap.to_dict() for gap in self.gaps],
        }


@dataclass(frozen=True)
class MigrationReadinessReport:
    """Outcome of :func:`score_migration_readiness`.

    ``services`` holds one :class:`ServiceReadiness` per service, sorted by
    name; ``gaps`` holds every blocking gap ordered by severity, service and
    check.  ``deprecated_runtimes`` maps each tracked runtime name to its
    normalized record (``eol_date``, ``migrated``, ``services``, ``active``)
    and ``rollback_hooks`` maps each active hook name to its normalized
    record (``service``, ``tested``).
    """

    score: float
    grade: str
    ready: bool
    total_weight: float
    services: tuple[ServiceReadiness, ...]
    gaps: tuple[BlockingGap, ...]
    deprecated_runtimes: dict[str, dict[str, Any]] = field(hash=False)
    rollback_hooks: dict[str, dict[str, Any]] = field(hash=False)

    @property
    def blocked_services(self) -> tuple[str, ...]:
        """Names of services with at least one blocking gap, sorted."""
        return tuple(service.name for service in self.services if service.blocked)

    @property
    def ready_services(self) -> tuple[str, ...]:
        """Names of ready services, sorted."""
        return tuple(service.name for service in self.services if service.ready)

    def service(self, name: str) -> ServiceReadiness:
        """Return the readiness of service ``name``; ``KeyError`` if absent."""
        for service in self.services:
            if service.name == name:
                return service
        raise KeyError(name)

    def gaps_by_severity(self) -> dict[str, tuple[BlockingGap, ...]]:
        """Group blocking gaps by severity, in :data:`SEVERITIES` order."""
        grouped: dict[str, tuple[BlockingGap, ...]] = {}
        for severity in SEVERITIES:
            matching = tuple(gap for gap in self.gaps if gap.severity == severity)
            if matching:
                grouped[severity] = matching
        return grouped

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": self.score,
            "grade": self.grade,
            "ready": self.ready,
            "total_weight": self.total_weight,
            "blocked_services": list(self.blocked_services),
            "ready_services": list(self.ready_services),
            "services": [service.to_dict() for service in self.services],
            "gaps": [gap.to_dict() for gap in self.gaps],
            "deprecated_runtimes": {
                name: dict(self.deprecated_runtimes[name]) for name in self.deprecated_runtimes
            },
            "rollback_hooks": {
                name: dict(self.rollback_hooks[name]) for name in self.rollback_hooks
            },
        }


# --------------------------------------------------------------------------- #
# Field parsing helpers
# --------------------------------------------------------------------------- #


def _require_name(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value.strip()


def _optional_text(value: object, field_name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a string or None")
    return value.strip() or None


def _optional_bool(value: object, field_name: str) -> bool | None:
    if value is None:
        return None
    if not isinstance(value, bool):
        raise TypeError(f"{field_name} must be a boolean or None")
    return value


def _fraction(value: object, field_name: str, *, scale: float = 1.0) -> float:
    """Return ``value / scale`` for a number or boolean in ``[0, scale]``."""
    if value is None:
        return 0.0
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise TypeError(f"{field_name} must be a finite number or boolean")
    number = float(value)
    if not 0.0 <= number <= scale:
        raise ValueError(f"{field_name} must be between 0 and {scale:g}")
    return number / scale


def _iso_date(value: object, field_name: str) -> str | None:
    if value is None or value == "":
        return None
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be an ISO date string or None")
    try:
        return date.fromisoformat(value.strip()).isoformat()
    except ValueError:
        raise ValueError(f"{field_name} is not a valid ISO date: {value!r}") from None


def _names(value: object, field_name: str) -> list[str]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        raise TypeError(f"{field_name} must be an iterable of names")
    result: set[str] = set()
    for item in value:
        if not isinstance(item, str):
            raise TypeError(f"{field_name} entries must be non-empty strings")
        text = item.strip()
        if not text:
            raise ValueError(f"{field_name} entries must be non-empty strings")
        result.add(text)
    return sorted(result)


def _breaking_count(value: object, field_name: str) -> int:
    if value is None:
        return 0
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        if value < 0:
            raise ValueError(f"{field_name} must not be negative")
        return value
    if isinstance(value, (Sequence, set, frozenset)) and not isinstance(value, (str, bytes)):
        return len(value)
    raise TypeError(f"{field_name} must be a boolean, integer or sequence")


# --------------------------------------------------------------------------- #
# Inventory parsing
# --------------------------------------------------------------------------- #


def _parse_services(raw_services: object) -> list[tuple[str, Mapping[str, Any], list[str]]]:
    if raw_services is None:
        return []
    if isinstance(raw_services, (str, bytes, Mapping)) or not isinstance(raw_services, Iterable):
        raise TypeError("services must be a list of mappings")
    entries: list[tuple[str, Mapping[str, Any], list[str]]] = []
    seen: set[str] = set()
    for index, raw in enumerate(raw_services):
        if not isinstance(raw, Mapping):
            raise TypeError(f"service #{index} must be a mapping")
        name = raw.get("name")
        if not isinstance(name, str):
            raise TypeError(f"service #{index} name must be a non-empty string")
        name = name.strip()
        if not name:
            raise ValueError(f"service #{index} name must be a non-empty string")
        if name in seen:
            raise ValueError(f"duplicate service: {name!r}")
        seen.add(name)
        depends = _names(raw.get("depends_on", ()), f"{name}: depends_on")
        entries.append((name, raw, depends))
    names = {name for name, _, _ in entries}
    for name, _, depends in entries:
        unknown = [dep for dep in depends if dep not in names]
        if unknown:
            raise ValueError(f"service {name!r} depends on unknown service(s): {', '.join(unknown)}")
    entries.sort(key=lambda entry: entry[0])
    return entries


def _parse_hooks(raw_hooks: object, names: set[str]) -> list[dict[str, Any]]:
    if raw_hooks is None:
        return []
    if isinstance(raw_hooks, (str, bytes, Mapping)) or not isinstance(raw_hooks, Iterable):
        raise TypeError("rollback_hooks must be a list of mappings")
    hooks: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, raw in enumerate(raw_hooks):
        if not isinstance(raw, Mapping):
            raise TypeError(f"rollback hook #{index} must be a mapping")
        name = _require_name(raw.get("name"), f"rollback hook #{index} name")
        if name in seen:
            raise ValueError(f"duplicate rollback hook: {name!r}")
        seen.add(name)
        service = _require_name(raw.get("service"), f"{name}: service")
        if service not in names:
            raise ValueError(f"rollback hook {name!r} refers to unknown service {service!r}")
        enabled = _optional_bool(raw.get("hook"), f"{name}: hook")
        tested = _optional_bool(raw.get("tested"), f"{name}: tested")
        if enabled is False:
            continue
        hooks.append({"name": name, "service": service, "tested": tested is True})
    hooks.sort(key=lambda hook: hook["name"])
    return hooks


def _parse_runtimes(raw_runtimes: object, names: set[str]) -> dict[str, dict[str, Any]]:
    if raw_runtimes is None:
        return {}
    if isinstance(raw_runtimes, (str, bytes, Mapping)) or not isinstance(raw_runtimes, Iterable):
        raise TypeError("deprecated_runtimes must be a list of mappings")
    runtimes: dict[str, dict[str, Any]] = {}
    for index, raw in enumerate(raw_runtimes):
        if not isinstance(raw, Mapping):
            raise TypeError(f"deprecated runtime #{index} must be a mapping")
        name = _require_name(raw.get("name"), f"deprecated runtime #{index} name")
        if name in runtimes:
            raise ValueError(f"duplicate deprecated runtime: {name!r}")
        eol = _iso_date(raw.get("eol_date"), f"{name}: eol_date")
        migrated = _optional_bool(raw.get("migrated"), f"{name}: migrated") is True
        services = _names(raw.get("services", ()), f"{name}: services")
        unknown = [service for service in services if service not in names]
        if unknown:
            raise ValueError(f"deprecated runtime {name!r} refers to unknown service(s): {', '.join(unknown)}")
        runtimes[name] = {
            "eol_date": eol,
            "migrated": migrated,
            "services": services,
            "active": bool(services) and not migrated,
        }
    return {name: runtimes[name] for name in sorted(runtimes)}


# --------------------------------------------------------------------------- #
# Per-service scoring
# --------------------------------------------------------------------------- #


def _gap(service: str, check: str, severity: str, message: str) -> BlockingGap:
    return BlockingGap(
        service=service,
        check=check,
        severity=severity,
        message=message,
        remediation=_REMEDIATION[check],
    )


def _signoff(raw: Mapping[str, Any], name: str) -> float:
    owner = _optional_text(raw.get("owner"), f"{name}: owner")
    if "required_signoffs" in raw and raw["required_signoffs"] is not None:
        required = set(_names(raw["required_signoffs"], f"{name}: required_signoffs"))
        if not required:
            raise ValueError(f"{name}: required_signoffs must not be empty")
    else:
        required = {owner if owner is not None else "auditor"}
    value = raw.get("owners_signed_off")
    if isinstance(value, str) and value.strip() == "auditor":
        value = True
    if value is None:
        return 0.0
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError(f"{name}: owners_signed_off must be a non-empty string")
        signed = {text}
    elif isinstance(value, Iterable) and not isinstance(value, (bytes, Mapping)):
        signed = set(_names(value, f"{name}: owners_signed_off"))
    else:
        raise TypeError(f"{name}: owners_signed_off must be a boolean, string or list of names")
    return len(required & signed) / len(required)


def _rollback(raw: Mapping[str, Any], name: str, hooks: Sequence[Mapping[str, Any]]) -> tuple[bool, bool]:
    """Return ``(present, tested)`` for the service's rollback capability."""
    rollback = raw.get("rollback")
    present: bool | None = None
    tested: bool | None = None
    if isinstance(rollback, bool):
        present = rollback
    elif rollback is not None:
        if not isinstance(rollback, Mapping):
            raise TypeError(f"{name}: rollback must be a boolean, a mapping or None")
        present = _optional_bool(rollback.get("hook"), f"{name}: rollback.hook")
        tested = _optional_bool(rollback.get("tested"), f"{name}: rollback.tested")
    if present is None:
        present = _optional_bool(raw.get("rollback_hook"), f"{name}: rollback_hook")
    if tested is None:
        tested = _optional_bool(raw.get("rollback_tested"), f"{name}: rollback_tested")
    if hooks and present is not False:
        present = True
        tested = bool(tested) or any(hook["tested"] for hook in hooks)
    if not present:
        return False, False
    return True, bool(tested)


def _evaluate_service(
    name: str,
    raw: Mapping[str, Any],
    hooks: Sequence[Mapping[str, Any]],
) -> ServiceReadiness:
    coverage = _fraction(raw.get("characterization_tests"), f"{name}: characterization_tests")
    breaking = _breaking_count(raw.get("breaking_changes"), f"{name}: breaking_changes")
    compatibility = _optional_bool(raw.get("api_compatibility_check"), f"{name}: api_compatibility_check")
    drained = _fraction(raw.get("traffic_drained"), f"{name}: traffic_drained", scale=100.0)
    signoff = _signoff(raw, name)
    scheduled = _optional_bool(raw.get("scheduled_window"), f"{name}: scheduled_window")
    hook_present, hook_tested = _rollback(raw, name, hooks)

    api_covered = breaking == 0 or compatibility is True
    checks = {
        "characterization_tests": CHECK_WEIGHTS["characterization_tests"] * coverage,
        "api_compatibility": CHECK_WEIGHTS["api_compatibility"] if api_covered else 0.0,
        "rollback": 0.0
        if not hook_present
        else (CHECK_WEIGHTS["rollback"] if hook_tested else CHECK_WEIGHTS["rollback"] / 2.0),
        "traffic_drain": CHECK_WEIGHTS["traffic_drain"] * drained,
        "owners_signed_off": CHECK_WEIGHTS["owners_signed_off"] * signoff,
        "scheduled_window": CHECK_WEIGHTS["scheduled_window"] if scheduled else 0.0,
    }

    gaps: list[BlockingGap] = []
    if coverage < 1.0:
        gaps.append(
            _gap(
                name,
                "characterization_tests",
                "high",
                "characterization tests cover %.0f%% of the behaviour" % (coverage * 100),
            )
        )
    if breaking > 0 and compatibility is not True:
        gaps.append(
            _gap(
                name,
                "api_compatibility",
                "critical",
                f"{breaking} breaking change(s) are not covered by an API compatibility check",
            )
        )
    elif compatibility is not True:
        gaps.append(
            _gap(
                name,
                "api_compatibility",
                "medium",
                "no API compatibility check is recorded for the target runtime",
            )
        )
    if not hook_present:
        gaps.append(_gap(name, "rollback", "critical", "no rollback hook is defined for this service"))
    elif not hook_tested:
        gaps.append(_gap(name, "rollback", "medium", "the rollback hook has not been tested"))
    if drained < 1.0:
        if drained == 0.0:
            gaps.append(
                _gap(name, "traffic_drain", "high", "no traffic has been moved off the legacy runtime")
            )
        else:
            gaps.append(
                _gap(
                    name,
                    "traffic_drain",
                    "medium",
                    "%.0f%% of traffic remains on the legacy runtime" % ((1.0 - drained) * 100),
                )
            )
    if signoff < 1.0:
        gaps.append(
            _gap(
                name,
                "owners_signed_off",
                "high",
                "%.0f%% of required owners have signed off" % (signoff * 100),
            )
        )
    if scheduled is not True:
        gaps.append(_gap(name, "scheduled_window", "low", "no migration window has been scheduled"))

    criticality = _optional_text(raw.get("criticality"), f"{name}: criticality")
    criticality = DEFAULT_CRITICALITY if criticality is None else criticality.lower()
    weight = CRITICALITY_WEIGHTS.get(criticality, CRITICALITY_WEIGHTS[DEFAULT_CRITICALITY])
    explicit = raw.get("weight")
    if explicit is not None:
        if isinstance(explicit, bool) or not isinstance(explicit, (int, float)):
            raise TypeError(f"{name}: weight must be a positive number")
        if not math.isfinite(float(explicit)) or explicit <= 0:
            raise ValueError(f"{name}: weight must be a positive number")
        weight = float(explicit)

    score = round(min(100.0, max(0.0, math.fsum(checks.values()))), 1)
    return ServiceReadiness(
        name=name,
        runtime=_optional_text(raw.get("runtime"), f"{name}: runtime"),
        target_runtime=_optional_text(raw.get("target_runtime"), f"{name}: target_runtime"),
        criticality=criticality,
        weight=weight,
        score=score,
        grade=letter_grade(score),
        ready=not gaps,
        blocked=bool(gaps),
        blocking_checks=tuple(sorted({gap.check for gap in gaps})),
        checks=checks,
        gaps=tuple(gaps),
    )


def _propagate_blocked(
    services: dict[str, ServiceReadiness],
    dependencies: Mapping[str, list[str]],
) -> dict[str, ServiceReadiness]:
    """Add a ``depends_on`` gap to every service waiting on a blocked one.

    A service that is blocked by its own gaps counts as blocked too, so its
    dependents always receive the inherited ``depends_on`` gap.
    """
    blocked = {name for name, service in services.items() if service.blocked}
    inherited: set[str] = set()
    while True:
        wave = sorted(
            name
            for name, deps in dependencies.items()
            if name not in inherited
            and any(dep in blocked or dep in inherited for dep in deps)
        )
        if not wave:
            break
        inherited.update(wave)
    result: dict[str, ServiceReadiness] = {}
    for name in sorted(services):
        service = services[name]
        waiting_on = sorted(
            dep for dep in dependencies.get(name, ()) if dep in blocked or dep in inherited
        )
        if not waiting_on:
            result[name] = service
            continue
        gap = _gap(
            name,
            "depends_on",
            "high",
            f"waits on blocked service(s): {', '.join(waiting_on)}",
        )
        result[name] = ServiceReadiness(
            name=service.name,
            runtime=service.runtime,
            target_runtime=service.target_runtime,
            criticality=service.criticality,
            weight=service.weight,
            score=service.score,
            grade=service.grade,
            ready=False,
            blocked=True,
            blocking_checks=tuple(sorted(set(service.blocking_checks) | {"depends_on"})),
            checks=service.checks,
            gaps=service.gaps + (gap,),
        )
    return result


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #


def score_migration_readiness(inventory: Mapping[str, Any]) -> MigrationReadinessReport:
    """Score a legacy runtime migration inventory.

    ``inventory`` is described in the module docstring.  Returns a
    :class:`MigrationReadinessReport`; raises ``TypeError`` for wrongly typed
    input and ``ValueError`` for duplicate or unknown names, invalid dates or
    out-of-range numbers.
    """
    if not isinstance(inventory, Mapping):
        raise TypeError("inventory must be a mapping")

    entries = _parse_services(inventory.get("services"))
    names = {name for name, _, _ in entries}
    hooks = _parse_hooks(inventory.get("rollback_hooks"), names)
    runtimes = _parse_runtimes(inventory.get("deprecated_runtimes"), names)

    hooks_by_service: dict[str, list[Mapping[str, Any]]] = {}
    for hook in hooks:
        hooks_by_service.setdefault(hook["service"], []).append(hook)

    dependencies = {name: deps for name, _, deps in entries}
    evaluated = {
        name: _evaluate_service(name, raw, hooks_by_service.get(name, ()))
        for name, raw, _ in entries
    }
    evaluated = _propagate_blocked(evaluated, dependencies)

    ordered = tuple(evaluated[name] for name in sorted(evaluated))
    gaps = sorted(
        (gap for service in ordered for gap in service.gaps),
        key=lambda gap: (_SEVERITY_RANK[gap.severity], gap.service, _CHECK_INDEX[gap.check]),
    )
    total_weight = round(math.fsum(service.weight for service in ordered), 4)
    if ordered and total_weight > 0:
        weighted = math.fsum(service.score * service.weight for service in ordered) / total_weight
        score = round(min(100.0, max(0.0, weighted)), 1)
    else:
        score = 0.0
    ready = bool(ordered) and not gaps and not any(record["active"] for record in runtimes.values())
    return MigrationReadinessReport(
        score=score,
        grade=letter_grade(score),
        ready=ready,
        total_weight=total_weight,
        services=ordered,
        gaps=tuple(gaps),
        deprecated_runtimes=runtimes,
        rollback_hooks={
            hook["name"]: {"service": hook["service"], "tested": hook["tested"]} for hook in hooks
        },
    )
