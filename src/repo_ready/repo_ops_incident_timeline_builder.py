"""Merge operational events from several log sources into one incident timeline.

Pure standard library.  :func:`build_incident_timeline` takes a mapping of
log source name (for example ``"ci"`` or ``"deploy"``) to an iterable of event
mappings with:

- ``timestamp``: ISO 8601 date-time, required; naive values are read as UTC
  and offset-aware values are converted to UTC;
- ``message``: what happened, required;
- ``severity``: one of :data:`SEVERITIES`, optional, defaults to ``info``;
- ``repo``: ``"public repo"`` or ``"private repo"``, optional.

Events are ordered by UTC timestamp, then by source name, then by their
position within the source, so the output is deterministic whatever the
input mapping order.  :func:`render_timeline_markdown` renders the merged
timeline for an incident report signed by the Ormas team.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone

__all__ = [
    "REPO_SCOPES",
    "SEVERITIES",
    "TimelineEvent",
    "build_incident_timeline",
    "render_timeline_markdown",
]

#: Severities from least to most severe.
SEVERITIES = ("info", "warning", "error", "critical")

#: Allowed values of an event's ``repo`` field.
REPO_SCOPES = ("public repo", "private repo")

SIGNATURE = "The Ormas team"


@dataclass(frozen=True)
class TimelineEvent:
    """One event on the merged timeline; ``timestamp`` is a UTC ISO string."""

    timestamp: str
    source: str
    message: str
    severity: str = "info"
    repo: str = ""
    index: int = 0


def _parse_timestamp(value: object, where: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where}: timestamp must be a non-empty ISO string, got {value!r}")
    text = value.strip()
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        raise ValueError(f"{where}: timestamp is not valid ISO 8601: {value!r}") from None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _event(source: str, index: int, item: object) -> tuple[datetime, TimelineEvent]:
    where = f"{source}[{index}]"
    if not isinstance(item, Mapping):
        raise ValueError(f"{where}: event must be a mapping, got {type(item).__name__}")
    moment = _parse_timestamp(item.get("timestamp"), where)
    message = item.get("message")
    if not isinstance(message, str) or not message.strip():
        raise ValueError(f"{where}: event has no message")
    severity = item.get("severity") or "info"
    if severity not in SEVERITIES:
        raise ValueError(f"{where}: unknown severity {severity!r}")
    repo = item.get("repo") or ""
    if repo and repo not in REPO_SCOPES:
        raise ValueError(f"{where}: repo must be one of {REPO_SCOPES}, got {repo!r}")
    event = TimelineEvent(
        timestamp=moment.isoformat().replace("+00:00", "Z"),
        source=source,
        message=message.strip(),
        severity=str(severity),
        repo=str(repo),
        index=index,
    )
    return moment, event


def build_incident_timeline(
    sources: Mapping[str, Iterable[Mapping[str, object]]],
) -> list[TimelineEvent]:
    """Return every event of ``sources`` merged in chronological order.

    Raises :class:`ValueError` when a source name is empty, an event is not a
    mapping, or an event has an invalid timestamp, message, severity or repo.
    """
    if not isinstance(sources, Mapping):
        raise ValueError("sources must be a mapping of source name to events")
    keyed: list[tuple[datetime, str, int, TimelineEvent]] = []
    for raw_name, events in sources.items():
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ValueError(f"source name must be a non-empty string, got {raw_name!r}")
        name = raw_name.strip()
        if isinstance(events, (str, bytes, Mapping)):
            raise ValueError(f"{name}: events must be a sequence of mappings")
        for index, item in enumerate(events):
            moment, event = _event(name, index, item)
            keyed.append((moment, name, index, event))
    keyed.sort(key=lambda entry: entry[:3])
    return [entry[3] for entry in keyed]


def _cell(text: str) -> str:
    return text.replace("|", "\\|") if text else "-"


def render_timeline_markdown(
    events: Iterable[TimelineEvent], *, title: str = "Incident timeline"
) -> str:
    """Render ``events`` as a signed Markdown summary and table, in given order."""
    events = list(events)
    lines = [f"## {title}", ""]
    if not events:
        lines.append("_No operational events recorded._")
    else:
        counts = {s: sum(e.severity == s for e in events) for s in SEVERITIES}
        lines.append(", ".join(f"{s}: {counts[s]}" for s in SEVERITIES))
        lines += [
            "",
            "| Time (UTC) | Severity | Source | Repo | Event |",
            "| --- | --- | --- | --- | --- |",
        ]
        for e in events:
            row = [e.timestamp, e.severity, _cell(e.source), _cell(e.repo), _cell(e.message)]
            lines.append("| " + " | ".join(row) + " |")
    lines += ["", f"_{SIGNATURE}_"]
    return "\n".join(lines) + "\n"
