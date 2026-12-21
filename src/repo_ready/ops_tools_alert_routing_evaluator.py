"""Route operational alerts to notification channels.

``evaluate_alert`` decides, for one alert, which channels are notified now and
which are held until quiet hours end.  Routing uses three inputs:

- severity: Graded levels ``info`` < ``warning`` < ``error`` < ``critical``;
- subsystem: the part of a public repo or private repo operation that raised
  the alert;
- quiet hours: an optional daily schedule attached to each route.

Routes are evaluated in the order given.  A route matches when the alert is at
least ``min_severity`` and its subsystem is listed (an empty list matches every
subsystem).  Channels accumulate across matching routes until a matching route
with ``stop=True``.  If no route matches, the policy's ``default_channels`` are
notified immediately.

A route inside its quiet hours holds its channels unless the alert is at least
``bypass_severity``.  A channel notified immediately by any route is never also
held, and a channel held by several routes keeps the earliest release time.

Quiet hours use a fixed UTC offset (no daylight saving rules).  The window
includes ``start`` and excludes ``end``, and may cross midnight; ``days``
(Monday is ``0``) names the local days on which a window *starts*.

The module never reads the clock or sends anything: the alert carries its own
timezone-aware timestamp, so identical inputs give identical decisions.  Only
the Python standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, time, timedelta, timezone
from typing import Any

__all__ = [
    "SEVERITIES",
    "Alert",
    "HeldNotification",
    "QuietHours",
    "Route",
    "RoutingDecision",
    "RoutingPolicy",
    "evaluate_alert",
    "evaluate_alerts",
    "parse_policy",
    "render_routing_report",
]

#: Severity names from least to most urgent.
SEVERITIES: tuple[str, ...] = ("info", "warning", "error", "critical")

_ALL_DAYS: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6)
_CLOCK_RE = re.compile(r"([01][0-9]|2[0-3]):([0-5][0-9])")


def _text(value: object, field: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a str")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field} must not be empty")
    return cleaned


def _severity(value: object, field: str) -> str:
    name = _text(value, field).lower()
    if name not in SEVERITIES:
        raise ValueError(f"{field} must be one of: {', '.join(SEVERITIES)}")
    return name


def _sequence(value: object, field: str) -> tuple[Any, ...]:
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"{field} must be a list or tuple")
    return tuple(value)


def _names(value: object, field: str, *, lower: bool = False) -> tuple[str, ...]:
    """Validate a sequence of names, dropping duplicates but keeping order."""
    names = (_text(item, f"{field} entry") for item in _sequence(value, field))
    return tuple(dict.fromkeys(n.lower() if lower else n for n in names))


def _clock(value: object, field: str) -> time:
    match = _CLOCK_RE.fullmatch(_text(value, field))
    if match is None:
        raise ValueError(f"{field} must use 24-hour HH:MM format")
    return time(int(match.group(1)), int(match.group(2)))


@dataclass(frozen=True)
class Alert:
    """One operational alert.  ``timestamp`` must be timezone-aware."""

    alert_id: str
    severity: str
    subsystem: str
    timestamp: datetime

    def __post_init__(self) -> None:
        object.__setattr__(self, "alert_id", _text(self.alert_id, "alert_id"))
        object.__setattr__(self, "severity", _severity(self.severity, "severity"))
        object.__setattr__(self, "subsystem", _text(self.subsystem, "subsystem").lower())
        if not isinstance(self.timestamp, datetime):
            raise TypeError("timestamp must be a datetime")
        if self.timestamp.utcoffset() is None:
            raise ValueError("timestamp must be timezone-aware")


@dataclass(frozen=True)
class QuietHours:
    """A daily window, in local ``HH:MM`` time, during which alerts are held."""

    start: str
    end: str
    utc_offset_minutes: int = 0
    days: tuple[int, ...] = _ALL_DAYS
    bypass_severity: str = "critical"

    def __post_init__(self) -> None:
        if _clock(self.start, "start") == _clock(self.end, "end"):
            raise ValueError("start and end must differ")
        offset = self.utc_offset_minutes
        if not isinstance(offset, int) or isinstance(offset, bool):
            raise TypeError("utc_offset_minutes must be an int")
        if not -1440 < offset < 1440:
            raise ValueError("utc_offset_minutes must be within one day")
        days = _sequence(self.days, "days")
        for day in days:
            if not isinstance(day, int) or isinstance(day, bool):
                raise TypeError("days entries must be int")
            if day not in _ALL_DAYS:
                raise ValueError("days entries must be from 0 (Monday) to 6 (Sunday)")
        if not days:
            raise ValueError("days must not be empty")
        object.__setattr__(self, "start", self.start.strip())
        object.__setattr__(self, "end", self.end.strip())
        object.__setattr__(self, "days", tuple(sorted(set(days))))
        object.__setattr__(
            self, "bypass_severity", _severity(self.bypass_severity, "bypass_severity")
        )

    def release_at(self, moment: datetime) -> datetime | None:
        """Return when the window covering ``moment`` ends, in UTC.

        Returns ``None`` when ``moment`` is outside quiet hours.  Raises
        ``ValueError`` when the calculation leaves the supported date range.
        """
        if not isinstance(moment, datetime):
            raise TypeError("moment must be a datetime")
        if moment.utcoffset() is None:
            raise ValueError("moment must be timezone-aware")
        zone = timezone(timedelta(minutes=self.utc_offset_minutes))
        start = _clock(self.start, "start")
        end = _clock(self.end, "end")
        try:
            local = moment.astimezone(zone)
            clock = local.time()
            first_day = local.date()
            end_day = first_day
            if start < end:
                if not start <= clock < end:
                    return None
            elif clock >= start:
                end_day = first_day + timedelta(days=1)
            elif clock < end:
                first_day = first_day - timedelta(days=1)
            else:
                return None
            if first_day.weekday() not in self.days:
                return None
            return datetime.combine(end_day, end, zone).astimezone(timezone.utc)
        except OverflowError as error:
            raise ValueError("moment is outside the supported date range") from error


@dataclass(frozen=True)
class Route:
    """A routing rule.  See the module docstring for matching behaviour."""

    name: str
    channels: tuple[str, ...]
    min_severity: str = "info"
    subsystems: tuple[str, ...] = ()
    quiet_hours: QuietHours | None = None
    stop: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _text(self.name, "name"))
        channels = _names(self.channels, "channels")
        if not channels:
            raise ValueError("channels must not be empty")
        object.__setattr__(self, "channels", channels)
        object.__setattr__(
            self, "min_severity", _severity(self.min_severity, "min_severity")
        )
        object.__setattr__(
            self, "subsystems", _names(self.subsystems, "subsystems", lower=True)
        )
        if self.quiet_hours is not None and not isinstance(self.quiet_hours, QuietHours):
            raise TypeError("quiet_hours must be a QuietHours or None")
        if not isinstance(self.stop, bool):
            raise TypeError("stop must be a bool")

    def matches(self, alert: Alert) -> bool:
        if SEVERITIES.index(alert.severity) < SEVERITIES.index(self.min_severity):
            return False
        return not self.subsystems or alert.subsystem in self.subsystems


@dataclass(frozen=True)
class RoutingPolicy:
    """Ordered routes plus the channels used when none of them match."""

    routes: tuple[Route, ...]
    default_channels: tuple[str, ...]

    def __post_init__(self) -> None:
        routes = _sequence(self.routes, "routes")
        if not all(isinstance(route, Route) for route in routes):
            raise TypeError("routes entries must be Route instances")
        if len({route.name for route in routes}) != len(routes):
            raise ValueError("route names must be unique")
        object.__setattr__(self, "routes", routes)
        defaults = _names(self.default_channels, "default_channels")
        if not defaults:
            raise ValueError("default_channels must not be empty")
        object.__setattr__(self, "default_channels", defaults)


@dataclass(frozen=True)
class HeldNotification:
    """A channel to notify once quiet hours end (``release_at`` is UTC)."""

    channel: str
    release_at: datetime

    def to_dict(self) -> dict[str, str]:
        return {"channel": self.channel, "release_at": self.release_at.isoformat()}


@dataclass(frozen=True)
class RoutingDecision:
    """The outcome for one alert, in route and channel declaration order."""

    alert_id: str
    severity: str
    subsystem: str
    immediate: tuple[str, ...]
    held: tuple[HeldNotification, ...]
    matched_routes: tuple[str, ...]
    used_default: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "alert_id": self.alert_id,
            "severity": self.severity,
            "subsystem": self.subsystem,
            "immediate": list(self.immediate),
            "held": [item.to_dict() for item in self.held],
            "matched_routes": list(self.matched_routes),
            "used_default": self.used_default,
        }


def evaluate_alert(alert: Alert, policy: RoutingPolicy) -> RoutingDecision:
    """Decide where ``alert`` goes under ``policy``."""
    if not isinstance(alert, Alert):
        raise TypeError("alert must be an Alert")
    if not isinstance(policy, RoutingPolicy):
        raise TypeError("policy must be a RoutingPolicy")

    matched: list[str] = []
    # Channel -> release time, or None for immediate delivery.
    delivery: dict[str, datetime | None] = {}
    for route in policy.routes:
        if not route.matches(alert):
            continue
        matched.append(route.name)
        release: datetime | None = None
        quiet = route.quiet_hours
        if quiet is not None and SEVERITIES.index(alert.severity) < SEVERITIES.index(
            quiet.bypass_severity
        ):
            release = quiet.release_at(alert.timestamp)
        for channel in route.channels:
            if channel not in delivery:
                delivery[channel] = release
                continue
            current = delivery[channel]
            if current is not None and (release is None or release < current):
                delivery[channel] = release
        if route.stop:
            break

    if not matched:
        delivery = dict.fromkeys(policy.default_channels)

    return RoutingDecision(
        alert_id=alert.alert_id,
        severity=alert.severity,
        subsystem=alert.subsystem,
        immediate=tuple(c for c, release in delivery.items() if release is None),
        held=tuple(
            HeldNotification(c, release)
            for c, release in delivery.items()
            if release is not None
        ),
        matched_routes=tuple(matched),
        used_default=not matched,
    )


def evaluate_alerts(
    alerts: Iterable[Alert], policy: RoutingPolicy
) -> tuple[RoutingDecision, ...]:
    """Evaluate several alerts, preserving input order.

    Raises ``ValueError`` when two alerts share an ``alert_id``.
    """
    decisions: list[RoutingDecision] = []
    seen: set[str] = set()
    for alert in alerts:
        decision = evaluate_alert(alert, policy)
        if decision.alert_id in seen:
            raise ValueError(f"duplicate alert_id: {decision.alert_id}")
        seen.add(decision.alert_id)
        decisions.append(decision)
    return tuple(decisions)


def _fields(
    value: object, label: str, required: Sequence[str], optional: Sequence[str]
) -> dict[str, Any]:
    """Validate the keys of one configuration mapping."""
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be a mapping")
    unknown = sorted(str(k) for k in value if k not in (*required, *optional))
    if unknown:
        raise ValueError(f"{label} has unknown keys: {', '.join(unknown)}")
    missing = [k for k in required if k not in value]
    if missing:
        raise ValueError(f"{label} is missing keys: {', '.join(missing)}")
    return dict(value)


def parse_policy(data: Mapping[str, Any]) -> RoutingPolicy:
    """Build a :class:`RoutingPolicy` from plain data such as decoded JSON.

    Keys mirror the dataclass fields.  Unknown or missing keys raise
    ``ValueError`` so that a misspelled setting is never silently ignored.
    """
    top = _fields(data, "policy", ("routes", "default_channels"), ())
    routes: list[Route] = []
    for item in _sequence(top["routes"], "routes"):
        route = _fields(
            item,
            "route",
            ("name", "channels"),
            ("min_severity", "subsystems", "quiet_hours", "stop"),
        )
        if route.get("quiet_hours") is not None:
            quiet = _fields(
                route["quiet_hours"],
                "quiet_hours",
                ("start", "end"),
                ("utc_offset_minutes", "days", "bypass_severity"),
            )
            route["quiet_hours"] = QuietHours(**quiet)
        routes.append(Route(**route))
    return RoutingPolicy(tuple(routes), top["default_channels"])


def render_routing_report(decisions: Iterable[RoutingDecision]) -> str:
    """Render decisions as plain text signed by The Ormas team."""
    lines = ["Alert routing report"]
    for decision in decisions:
        if not isinstance(decision, RoutingDecision):
            raise TypeError("decisions entries must be RoutingDecision instances")
        lines.append(
            f"{decision.alert_id} [{decision.severity}] {decision.subsystem}"
        )
        if decision.immediate:
            lines.append(f"  notify now: {', '.join(decision.immediate)}")
        for item in decision.held:
            lines.append(f"  hold until {item.release_at.isoformat()}: {item.channel}")
        if decision.used_default:
            lines.append("  no route matched; default channels used")
    if len(lines) == 1:
        lines.append("No alerts.")
    lines.append("The Ormas team")
    return "\n".join(lines)
