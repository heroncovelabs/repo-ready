"""Build a chronological deprecation and sunset timeline for SDKs and runtimes.

Pure standard library.  :func:`build_deprecation_timeline` takes detected
version findings, such as the ``findings`` of
:func:`repo_ready.eol_runtime_detector.detect_eol_runtimes`, as mappings with:

- ``name`` (or ``subject``): the SDK, API or runtime, required;
- ``version``: the detected version, optional;
- ``eol`` (or ``sunset``): ISO date on which support ends, optional;
- ``deprecated``: ISO date on which the version was deprecated, optional;
- ``source``: where the version was found, optional.

Each finding becomes a :class:`DeprecationMilestone` classified against the
injected ``today_iso`` by the days left until its sunset date:

- ``eol``: the sunset date is today or already passed;
- ``urgent``: fewer than 90 days remain;
- ``warning``: fewer than 180 days remain;
- ``healthy``: 180 days or more remain, or no sunset is announced.

Milestones are ordered by sunset date (undated ones last), then by name,
version and source, so the output is deterministic.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date

__all__ = [
    "STATUSES",
    "DeprecationMilestone",
    "build_deprecation_timeline",
    "render_timeline_markdown",
]

URGENT_DAYS = 90
WARNING_DAYS = 180

#: Statuses from most to least severe.
STATUSES = ("eol", "urgent", "warning", "healthy")

_STATUS_LABELS = {
    "eol": "EOL",
    "urgent": "Urgent",
    "warning": "Warning",
    "healthy": "Healthy",
}


@dataclass(frozen=True)
class DeprecationMilestone:
    """One dependency on the timeline; dates are ISO strings or ``None``."""

    name: str
    version: str
    sunset: str | None
    deprecated: str | None
    days_remaining: int | None
    status: str
    source: str = ""


def _parse_date(value: object, field: str) -> date | None:
    if value is None or value == "":
        return None
    if not isinstance(value, str):
        raise ValueError(f"{field} must be an ISO date string, got {value!r}")
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise ValueError(f"{field} is not a valid ISO date: {value!r}") from None


def _status(days_remaining: int | None) -> str:
    if days_remaining is None or days_remaining >= WARNING_DAYS:
        return "healthy"
    if days_remaining <= 0:
        return "eol"
    if days_remaining < URGENT_DAYS:
        return "urgent"
    return "warning"


def _milestone(item: Mapping[str, object], today: date) -> DeprecationMilestone:
    name = item.get("name") or item.get("subject")
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"finding has no name: {dict(item)!r}")
    sunset = _parse_date(item.get("eol") or item.get("sunset"), f"{name} sunset")
    deprecated = _parse_date(item.get("deprecated"), f"{name} deprecated")
    days_remaining = (sunset - today).days if sunset else None
    return DeprecationMilestone(
        name=name.strip(),
        version=str(item.get("version") or ""),
        sunset=sunset.isoformat() if sunset else None,
        deprecated=deprecated.isoformat() if deprecated else None,
        days_remaining=days_remaining,
        status=_status(days_remaining),
        source=str(item.get("source") or ""),
    )


def build_deprecation_timeline(
    items: Iterable[Mapping[str, object]], *, today_iso: str
) -> list[DeprecationMilestone]:
    """Return the milestones of ``items`` in chronological sunset order.

    Raises :class:`ValueError` when ``today_iso`` or a finding's date is not
    a valid ISO date, or when a finding has no name.
    """
    today = _parse_date(today_iso, "today_iso")
    if today is None:
        raise ValueError("today_iso is required")
    milestones = [_milestone(item, today) for item in items]
    return sorted(
        milestones,
        key=lambda m: (m.sunset is None, m.sunset or "", m.name, m.version, m.source),
    )


def _cell(text: str) -> str:
    return text.replace("|", "\\|") if text else "-"


def render_timeline_markdown(milestones: Iterable[DeprecationMilestone]) -> str:
    """Render ``milestones`` as a Markdown summary and table, in given order."""
    milestones = list(milestones)
    lines = ["## Deprecation timeline", ""]
    if not milestones:
        lines.append("_No SDK or runtime findings._")
        return "\n".join(lines) + "\n"

    counts = {status: sum(m.status == status for m in milestones) for status in STATUSES}
    lines.append(", ".join(f"{_STATUS_LABELS[s]}: {counts[s]}" for s in STATUSES))
    lines += [
        "",
        "| Status | Dependency | Version | Deprecated | Sunset | Days left | Source |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for m in milestones:
        days = "-" if m.days_remaining is None else str(m.days_remaining)
        row = [
            _STATUS_LABELS[m.status],
            _cell(m.name),
            _cell(m.version),
            _cell(m.deprecated or ""),
            _cell(m.sunset or ""),
            days,
            _cell(m.source),
        ]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"
