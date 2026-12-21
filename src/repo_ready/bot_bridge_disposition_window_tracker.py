"""Track Graded acceptance disposition windows for bot-bridge tasks.

Every Graded task delivered to a public repo or private repo opens a
disposition window. If no disposition (``accepted`` or ``rejected``) is
recorded before the window closes, the task times out automatically. This
module classifies each task relative to a caller-supplied ``now`` and surfaces
the ones approaching timeout.

Input is a list of mappings with ``task_id`` (str), ``repo_visibility``
(``"public repo"`` or ``"private repo"``), ``delivered_at`` (ISO-8601 string
or ``datetime``), optional ``window_hours`` (positive number) and optional
``disposition`` (``accepted`` / ``rejected``) with ``disposed_at``.

Statuses: ``disposed``, ``on_track``, ``approaching`` (remaining time at or
below the warning threshold) and ``timed_out``. Standard library only; the
clock is never read, so results are deterministic.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

DEFAULT_WINDOW_HOURS = 72.0
DEFAULT_WARNING_HOURS = 24.0
VISIBILITIES = ("public repo", "private repo")
DISPOSITIONS = ("accepted", "rejected")

DISPOSED = "disposed"
ON_TRACK = "on_track"
APPROACHING = "approaching"
TIMED_OUT = "timed_out"
STATUSES = (APPROACHING, ON_TRACK, TIMED_OUT, DISPOSED)
SIGNATURE = "The Ormas team"


@dataclass(frozen=True)
class WindowState:
    task_id: str
    repo_visibility: str
    status: str
    delivered_at: datetime
    deadline: datetime
    hours_remaining: float
    disposition: str | None = None


@dataclass(frozen=True)
class TrackResult:
    states: tuple[WindowState, ...]
    errors: tuple[str, ...]

    @property
    def approaching(self) -> tuple[WindowState, ...]:
        return tuple(s for s in self.states if s.status == APPROACHING)

    @property
    def timed_out(self) -> tuple[WindowState, ...]:
        return tuple(s for s in self.states if s.status == TIMED_OUT)


def parse_time(value: Any) -> datetime:
    """Parse an ISO-8601 string or datetime into an aware UTC datetime."""
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, str):
        text = value.strip()
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(text)
        except ValueError as exc:
            raise ValueError(f"invalid timestamp: {value!r}") from exc
    else:
        raise ValueError(f"invalid timestamp: {value!r}")
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _hours(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise ValueError(f"{name} must be a positive number")
    return float(value)


def classify(
    record: Mapping[str, Any],
    now: Any,
    warning_hours: float = DEFAULT_WARNING_HOURS,
    default_window_hours: float = DEFAULT_WINDOW_HOURS,
) -> WindowState:
    """Classify one task record; raises ``ValueError`` on invalid input."""
    if not isinstance(record, Mapping):
        raise ValueError("record must be a mapping")
    task_id = record.get("task_id")
    if not isinstance(task_id, str) or not task_id:
        raise ValueError("task_id must be a non-empty string")
    visibility = record.get("repo_visibility")
    if visibility not in VISIBILITIES:
        raise ValueError(f"repo_visibility must be one of {list(VISIBILITIES)}")
    if "delivered_at" not in record:
        raise ValueError("delivered_at is required")
    delivered = parse_time(record["delivered_at"])
    window = _hours(record.get("window_hours", default_window_hours), "window_hours")
    deadline = delivered + timedelta(hours=window)
    now_dt = parse_time(now)
    disposition = record.get("disposition")
    if disposition is not None and disposition not in DISPOSITIONS:
        raise ValueError(f"disposition must be one of {list(DISPOSITIONS)}")
    remaining = (deadline - now_dt).total_seconds() / 3600.0
    if disposition is not None:
        disposed_at = record.get("disposed_at")
        if disposed_at is None or parse_time(disposed_at) <= deadline:
            status = DISPOSED
        else:
            status = TIMED_OUT
            disposition = None
    elif remaining <= 0:
        status = TIMED_OUT
    elif remaining <= warning_hours:
        status = APPROACHING
    else:
        status = ON_TRACK
    return WindowState(
        task_id=task_id,
        repo_visibility=visibility,
        status=status,
        delivered_at=delivered,
        deadline=deadline,
        hours_remaining=round(remaining, 4),
        disposition=disposition,
    )


def track_windows(
    records: Iterable[Mapping[str, Any]],
    now: Any,
    warning_hours: float = DEFAULT_WARNING_HOURS,
    default_window_hours: float = DEFAULT_WINDOW_HOURS,
) -> TrackResult:
    """Classify all records; invalid ones become errors, not exceptions.

    States are ordered by urgency (approaching, on track, timed out,
    disposed), then by deadline, then by task id.
    """
    _hours(warning_hours, "warning_hours")
    _hours(default_window_hours, "default_window_hours")
    states: list[WindowState] = []
    errors: list[str] = []
    for index, record in enumerate(records):
        try:
            states.append(classify(record, now, warning_hours, default_window_hours))
        except ValueError as exc:
            errors.append(f"record {index}: {exc}")
    states.sort(key=lambda s: (STATUSES.index(s.status), s.deadline, s.task_id))
    return TrackResult(tuple(states), tuple(errors))


def render_markdown(result: TrackResult) -> str:
    """Render a deterministic summary of tasks needing attention."""
    lines = ["# Graded disposition windows", ""]
    counts = {s: sum(1 for x in result.states if x.status == s) for s in STATUSES}
    lines.append(", ".join(f"{s}: {counts[s]}" for s in STATUSES))
    lines.append("")
    if result.approaching:
        lines.append("## Approaching automatic timeout")
        for s in result.approaching:
            lines.append(
                f"- {s.task_id} ({s.repo_visibility}): {s.hours_remaining:.1f}h left,"
                f" deadline {s.deadline.isoformat()}"
            )
    else:
        lines.append("No tasks are approaching automatic timeout.")
    if result.timed_out:
        lines.extend(["", "## Timed out"])
        for s in result.timed_out:
            lines.append(f"- {s.task_id} ({s.repo_visibility})")
    if result.errors:
        lines.extend(["", "## Errors"])
        lines.extend(f"- {e}" for e in result.errors)
    lines.extend(["", f"Signed, {SIGNATURE}", ""])
    return "\n".join(lines)
