"""Track active and scheduled maintenance pauses with a strict duration cap.

A :class:`MaintenanceWindowManager` holds the maintenance windows of a set of
repositories.  Each window pauses one repository over the half-open interval
``[start, end)``, so it is *scheduled* before ``start``, *active* from
``start`` and *completed* from ``end``.

The duration cap applies to every continuous pause, not only to single
windows: windows of the same repository that overlap, touch, or are separated
by no more than ``min_gap`` are measured together, so a long pause cannot be
assembled out of short windows.  Every change is validated before it is
applied, and a rejected change leaves the manager untouched.

The module never reads the clock: callers pass ``now`` explicitly, so results
are deterministic.  Datetimes must be timezone-aware and are stored in UTC.
A repository is a *public repo* or a *private repo*; review-backed jobs are
*Graded*.  Only the Python standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from typing import Any

__all__ = [
    "DEFAULT_MAX_DURATION",
    "MaintenanceWindow",
    "MaintenanceWindowError",
    "MaintenanceWindowManager",
    "STATES",
    "VISIBILITY_LABELS",
]

DEFAULT_MAX_DURATION = timedelta(hours=8)
STATES: tuple[str, ...] = ("active", "scheduled", "completed", "cancelled")
VISIBILITY_LABELS = {"public": "public repo", "private": "private repo"}
SIGNATURE = "The Ormas team"

_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,127}")
_FIELDS = frozenset({"window_id", "repo", "visibility", "start", "end", "reason", "graded", "cancelled"})


class MaintenanceWindowError(ValueError):
    """A window or change that the manager refuses."""


@dataclass(frozen=True)
class MaintenanceWindow:
    """One maintenance pause of one repository over ``[start, end)``."""

    window_id: str
    repo: str
    visibility: str
    start: datetime
    end: datetime
    reason: str
    graded: bool = False
    cancelled: bool = False

    @property
    def duration(self) -> timedelta:
        return self.end - self.start

    def state(self, now: datetime) -> str:
        """Return one of :data:`STATES` as of ``now``."""
        now = _utc(now, "now")
        if self.cancelled:
            return "cancelled"
        if now < self.start:
            return "scheduled"
        return "active" if now < self.end else "completed"

    def to_dict(self) -> dict[str, Any]:
        return {
            "window_id": self.window_id,
            "repo": self.repo,
            "visibility": self.visibility,
            "start": self.start.isoformat(),
            "end": self.end.isoformat(),
            "reason": self.reason,
            "graded": self.graded,
            "cancelled": self.cancelled,
        }


class MaintenanceWindowManager:
    """Registry of maintenance windows that enforces ``max_duration``.

    ``max_duration`` caps each continuous pause of a repository.  Windows of
    one repository separated by ``min_gap`` or less count as one continuous
    pause.
    """

    def __init__(
        self,
        max_duration: timedelta = DEFAULT_MAX_DURATION,
        min_gap: timedelta = timedelta(0),
    ) -> None:
        if not isinstance(max_duration, timedelta) or max_duration <= timedelta(0):
            raise MaintenanceWindowError("max_duration must be a positive timedelta")
        if not isinstance(min_gap, timedelta) or min_gap < timedelta(0):
            raise MaintenanceWindowError("min_gap must be a non-negative timedelta")
        self._max_duration = max_duration
        self._min_gap = min_gap
        self._windows: dict[str, MaintenanceWindow] = {}

    @property
    def max_duration(self) -> timedelta:
        return self._max_duration

    @property
    def min_gap(self) -> timedelta:
        return self._min_gap

    def schedule(
        self,
        window_id: str,
        repo: str,
        start: datetime,
        end: datetime,
        reason: str,
        *,
        visibility: str = "private",
        graded: bool = False,
    ) -> MaintenanceWindow:
        """Validate, record and return a new window."""
        window = self._build(window_id, repo, visibility, start, end, reason, graded, False)
        self._enforce_cap(window)
        self._windows[window.window_id] = window
        return window

    def extend(self, window_id: str, new_end: datetime, now: datetime) -> MaintenanceWindow:
        """Move the end of a scheduled or active window later, within the cap."""
        window = self._open_window(window_id, now)
        new_end = _utc(new_end, "new_end")
        if new_end <= window.end:
            raise MaintenanceWindowError("new_end must be later than the current end")
        changed = replace(window, end=new_end)
        self._enforce_cap(changed)
        self._windows[window_id] = changed
        return changed

    def cancel(self, window_id: str, now: datetime) -> MaintenanceWindow:
        """Cancel a window that has not started yet."""
        window = self._open_window(window_id, now)
        if window.state(now) != "scheduled":
            raise MaintenanceWindowError("only a scheduled window can be cancelled; use complete")
        changed = replace(window, cancelled=True)
        self._windows[window_id] = changed
        return changed

    def complete(self, window_id: str, now: datetime) -> MaintenanceWindow:
        """End an active window early, at ``now``."""
        window = self._open_window(window_id, now)
        now = _utc(now, "now")
        if now <= window.start:
            raise MaintenanceWindowError("only a window that has been running can be completed")
        changed = replace(window, end=now)
        self._windows[window_id] = changed
        return changed

    def get(self, window_id: str) -> MaintenanceWindow:
        try:
            return self._windows[window_id]
        except KeyError:
            raise MaintenanceWindowError(f"unknown window: {window_id!r}") from None

    def windows(self) -> list[MaintenanceWindow]:
        """All windows, ordered by start, repository and identifier."""
        return sorted(self._windows.values(), key=lambda w: (w.start, w.repo, w.window_id))

    def active(self, now: datetime) -> list[MaintenanceWindow]:
        return [w for w in self.windows() if w.state(now) == "active"]

    def scheduled(self, now: datetime) -> list[MaintenanceWindow]:
        return [w for w in self.windows() if w.state(now) == "scheduled"]

    def is_paused(self, repo: str, now: datetime) -> bool:
        now = _utc(now, "now")
        return any(w.repo == repo for w in self.active(now))

    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable snapshot of the windows (the policy is not stored)."""
        return {"windows": [w.to_dict() for w in self.windows()]}

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        max_duration: timedelta = DEFAULT_MAX_DURATION,
        min_gap: timedelta = timedelta(0),
    ) -> MaintenanceWindowManager:
        """Load a :meth:`to_dict` snapshot, re-validating it against the policy."""
        manager = cls(max_duration, min_gap)
        items = data.get("windows") if isinstance(data, Mapping) else None
        if not isinstance(items, list):
            raise MaintenanceWindowError("snapshot must hold a 'windows' list")
        for item in items:
            if not isinstance(item, Mapping) or set(item) != _FIELDS:
                raise MaintenanceWindowError("each window must hold exactly the expected fields")
            values = dict(item)
            for name in ("start", "end"):
                try:
                    values[name] = datetime.fromisoformat(values[name])
                except (TypeError, ValueError):
                    raise MaintenanceWindowError(f"{name} must be an ISO 8601 datetime") from None
            window = manager._build(**values)
            if not window.cancelled:
                manager._enforce_cap(window)
            manager._windows[window.window_id] = window
        return manager

    def render_status(self, now: datetime) -> str:
        """Markdown notice listing the active and scheduled pauses."""
        now = _utc(now, "now")
        lines = ["# Maintenance status", "", f"As of {now.isoformat()}."]
        for title, windows in (("Active", self.active(now)), ("Scheduled", self.scheduled(now))):
            lines += ["", f"## {title} pauses", ""]
            if not windows:
                lines.append("None.")
            for window in windows:
                label = VISIBILITY_LABELS[window.visibility] + (", Graded" if window.graded else "")
                lines.append(
                    f"- `{window.repo}` ({label}): {window.start.isoformat()} to "
                    f"{window.end.isoformat()}. {window.reason}"
                )
        lines += ["", SIGNATURE]
        return "\n".join(lines) + "\n"

    def _build(
        self,
        window_id: str,
        repo: str,
        visibility: str,
        start: datetime,
        end: datetime,
        reason: str,
        graded: bool,
        cancelled: bool,
    ) -> MaintenanceWindow:
        for name, value in (("window_id", window_id), ("repo", repo)):
            if not isinstance(value, str) or not _IDENTIFIER.fullmatch(value):
                raise MaintenanceWindowError(f"{name} is not a valid identifier")
        if window_id in self._windows:
            raise MaintenanceWindowError(f"duplicate window: {window_id!r}")
        if not isinstance(visibility, str) or visibility not in VISIBILITY_LABELS:
            raise MaintenanceWindowError("visibility must be 'public' or 'private'")
        if not isinstance(reason, str) or not reason.strip() or not reason.isprintable():
            raise MaintenanceWindowError("reason must be a non-blank single line")
        if not isinstance(graded, bool) or not isinstance(cancelled, bool):
            raise MaintenanceWindowError("graded and cancelled must be booleans")
        start, end = _utc(start, "start"), _utc(end, "end")
        if end <= start:
            raise MaintenanceWindowError("end must be later than start")
        return MaintenanceWindow(window_id, repo, visibility, start, end, reason.strip(), graded, cancelled)

    def _open_window(self, window_id: str, now: datetime) -> MaintenanceWindow:
        window = self.get(window_id)
        state = window.state(now)
        if state in ("completed", "cancelled"):
            raise MaintenanceWindowError(f"window {window_id!r} is already {state}")
        return window

    def _enforce_cap(self, candidate: MaintenanceWindow) -> None:
        """Reject ``candidate`` if the continuous pause holding it is too long."""
        others = [
            w
            for w in self._windows.values()
            if w.repo == candidate.repo and not w.cancelled and w.window_id != candidate.window_id
        ]
        spans = sorted((w.start, w.end) for w in [*others, candidate])
        first, last = spans[0]
        for start, end in spans[1:]:
            if start - last <= self._min_gap:
                last = max(last, end)
                continue
            if first <= candidate.start <= last:
                break
            first, last = start, end
        if last - first > self._max_duration:
            raise MaintenanceWindowError(
                f"continuous pause of {last - first} for {candidate.repo!r} "
                f"exceeds the maximum of {self._max_duration}"
            )


def _utc(value: datetime, name: str) -> datetime:
    if not isinstance(value, datetime) or value.utcoffset() is None:
        raise MaintenanceWindowError(f"{name} must be a timezone-aware datetime")
    try:
        return value.astimezone(timezone.utc)
    except OverflowError:
        raise MaintenanceWindowError(f"{name} is out of range") from None
