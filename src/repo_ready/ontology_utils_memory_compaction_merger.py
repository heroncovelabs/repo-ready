"""Compact session memory by merging overlapping session notes.

A :class:`SessionNote` records one observation made during a work session
against either a ``"public repo"`` or a ``"private repo"``.  Notes overlap when
they share a scope and the same topic (compared case-insensitively with
whitespace collapsed).  :func:`merge_notes` folds each overlapping group into a
single :class:`MergedNote` that:

* keeps the provenance (``source`` and ``created_at``) of the earliest note,
* keeps the ``status`` of the most recently updated note,
* keeps every distinct body once, in chronological order,
* unions the tags.

Notes from a public repo and a private repo are never merged together, so
private repo content cannot leak into a public repo note.  Exact repeats of a
note are dropped; two different notes sharing a ``note_id`` are rejected.
Ties on timestamps are broken by ``note_id`` so the result never depends on
input order.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any

SCOPES = ("public repo", "private repo")


class NoteMergeError(ValueError):
    """Raised for malformed or conflicting session notes."""


def _require_text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise NoteMergeError(f"{field} must be a non-empty string")
    return value.strip()


def _require_aware(value: object, field: str) -> datetime:
    if not isinstance(value, datetime):
        raise NoteMergeError(f"{field} must be a datetime")
    if value.tzinfo is None or value.utcoffset() is None:
        raise NoteMergeError(f"{field} must be timezone-aware")
    return value


def _parse_timestamp(value: object, field: str) -> datetime:
    if isinstance(value, datetime):
        return _require_aware(value, field)
    if not isinstance(value, str):
        raise NoteMergeError(f"{field} must be an ISO 8601 string")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        raise NoteMergeError(f"{field} is not a valid ISO 8601 timestamp: {value!r}") from None
    return _require_aware(parsed, field)


def normalize_text(text: str) -> str:
    """Return ``text`` case-folded with runs of whitespace collapsed."""
    return " ".join(text.split()).casefold()


@dataclass(frozen=True)
class SessionNote:
    """One session note; fields are validated and trimmed on construction."""

    note_id: str
    scope: str
    topic: str
    body: str
    status: str
    source: str
    created_at: datetime
    updated_at: datetime
    tags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for field in ("note_id", "topic", "body", "status", "source"):
            object.__setattr__(self, field, _require_text(getattr(self, field), field))
        if self.scope not in SCOPES:
            raise NoteMergeError(
                f"note {self.note_id!r}: scope must be one of {', '.join(SCOPES)}"
            )
        _require_aware(self.created_at, "created_at")
        _require_aware(self.updated_at, "updated_at")
        if self.updated_at < self.created_at:
            raise NoteMergeError(f"note {self.note_id!r}: updated_at precedes created_at")
        if isinstance(self.tags, str):
            raise NoteMergeError(f"note {self.note_id!r}: tags must be a sequence of strings")
        try:
            tags = tuple(self.tags)
        except TypeError:
            raise NoteMergeError(
                f"note {self.note_id!r}: tags must be a sequence of strings"
            ) from None
        cleaned = {_require_text(tag, "tag") for tag in tags}
        object.__setattr__(self, "tags", tuple(sorted(cleaned)))

    @property
    def merge_key(self) -> tuple[str, str]:
        """The ``(scope, normalized topic)`` pair that defines overlap."""
        return (self.scope, normalize_text(self.topic))

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> SessionNote:
        """Build a note from a mapping with ISO 8601 timestamp strings."""
        if not isinstance(data, Mapping):
            raise NoteMergeError("note must be a mapping")
        required = ("note_id", "scope", "topic", "body", "status", "source", "created_at")
        missing = [key for key in required if key not in data]
        if missing:
            raise NoteMergeError(f"note is missing field(s): {', '.join(missing)}")
        created_at = _parse_timestamp(data["created_at"], "created_at")
        updated_raw = data.get("updated_at")
        updated_at = (
            created_at if updated_raw is None else _parse_timestamp(updated_raw, "updated_at")
        )
        return cls(
            note_id=data["note_id"],
            scope=data["scope"],
            topic=data["topic"],
            body=data["body"],
            status=data["status"],
            source=data["source"],
            created_at=created_at,
            updated_at=updated_at,
            tags=data.get("tags", ()),
        )


@dataclass(frozen=True)
class MergedNote:
    """The result of merging one group of overlapping session notes."""

    scope: str
    topic: str
    body: str
    status: str
    source: str
    created_at: datetime
    updated_at: datetime
    tags: tuple[str, ...]
    note_ids: tuple[str, ...]


def _dedupe(notes: Iterable[SessionNote]) -> list[SessionNote]:
    by_id: dict[str, SessionNote] = {}
    for note in notes:
        if not isinstance(note, SessionNote):
            raise NoteMergeError("notes must be SessionNote instances")
        existing = by_id.get(note.note_id)
        if existing is None:
            by_id[note.note_id] = note
        elif existing != note:
            raise NoteMergeError(f"conflicting notes share note_id {note.note_id!r}")
    return list(by_id.values())


def _merge_group(group: list[SessionNote]) -> MergedNote:
    chronological = sorted(group, key=lambda note: (note.created_at, note.note_id))
    earliest = chronological[0]
    latest = max(group, key=lambda note: (note.updated_at, note.note_id))
    bodies: dict[str, str] = {}
    for note in chronological:
        bodies.setdefault(normalize_text(note.body), note.body)
    tags = sorted({tag for note in group for tag in note.tags})
    return MergedNote(
        scope=earliest.scope,
        topic=earliest.topic,
        body="\n".join(bodies.values()),
        status=latest.status,
        source=earliest.source,
        created_at=earliest.created_at,
        updated_at=latest.updated_at,
        tags=tuple(tags),
        note_ids=tuple(note.note_id for note in chronological),
    )


def merge_notes(notes: Iterable[SessionNote]) -> tuple[MergedNote, ...]:
    """Deduplicate ``notes`` and merge each overlapping group.

    Results are ordered by earliest ``created_at``, then scope and topic.
    """
    if isinstance(notes, (str, bytes, Mapping)):
        raise NoteMergeError("notes must be an iterable of SessionNote instances")
    groups: dict[tuple[str, str], list[SessionNote]] = {}
    for note in _dedupe(notes):
        groups.setdefault(note.merge_key, []).append(note)
    merged = [_merge_group(group) for group in groups.values()]
    return tuple(
        sorted(merged, key=lambda m: (m.created_at, m.scope, normalize_text(m.topic)))
    )
