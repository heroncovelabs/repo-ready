"""Format Cockpit events as a deterministic, human-readable feed.

Pure standard library.  :func:`format_event_feed` takes a list of mappings,
each with the string keys:

- ``timestamp``: when the event happened, for example ``2026-01-02T03:04:05Z``;
- ``step_id``: the workflow step that emitted the event;
- ``kind``: the event kind, for example ``started`` or ``failed``;
- ``summary``: a short description of the event.

Events are sorted by ``(timestamp, step_id, kind)`` after sanitisation.  Control
characters, including newlines and tabs, are replaced by spaces, runs of
whitespace are collapsed and the ends are stripped.  Each event becomes the line
``[<timestamp>] <step_id>: <kind> - <summary>``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping

__all__ = ["REQUIRED_KEYS", "format_event_feed"]

#: Keys every event mapping must provide.
REQUIRED_KEYS = ("timestamp", "step_id", "kind", "summary")

_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]")
_SPACES = re.compile(r"\s+")


def _sanitize(value: str) -> str:
    return _SPACES.sub(" ", _CONTROL.sub(" ", value)).strip()


def _clean_event(event: Mapping[str, str], index: int) -> dict[str, str]:
    if not isinstance(event, Mapping):
        raise ValueError(f"event {index} must be a mapping, got {type(event).__name__}")
    missing = [key for key in REQUIRED_KEYS if key not in event]
    if missing:
        raise ValueError(f"event {index} is missing required keys: {', '.join(missing)}")
    cleaned: dict[str, str] = {}
    for key in REQUIRED_KEYS:
        value = event[key]
        if not isinstance(value, str):
            raise ValueError(f"event {index} key {key!r} must be a string, got {value!r}")
        cleaned[key] = _sanitize(value)
    return cleaned


def format_event_feed(events: list[dict[str, str]]) -> list[str]:
    """Return one feed line per event, ordered by timestamp, step and kind.

    An empty input gives an empty list.  Raises :class:`ValueError` when an
    event is not a mapping, lacks a required key, or has a non-string value.
    """
    cleaned = [_clean_event(event, i) for i, event in enumerate(events)]
    cleaned.sort(key=lambda e: (e["timestamp"], e["step_id"], e["kind"]))
    return [
        f"[{e['timestamp']}] {e['step_id']}: {e['kind']} - {e['summary']}"
        for e in cleaned
    ]
