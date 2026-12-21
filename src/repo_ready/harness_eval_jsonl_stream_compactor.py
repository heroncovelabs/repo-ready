"""Compact append-only JSONL state logs to the latest record per key.

A state log is a stream of JSON objects, one per line, where each object
carries a key (one or more top-level fields) and a later record for the same
key supersedes every earlier one.  :func:`compact_lines` and
:func:`compact_jsonl` keep only the latest record for each key and emit the
survivors in their original log order, so replaying the compacted log yields
the same final state as replaying the full log.

When ``tombstone_field`` is given, a record whose value for that field is
``true`` deletes its key: the tombstone and every earlier record for the key
are dropped, and a later record for the same key starts it afresh.

Blank lines are skipped.  Every other line must be a JSON object holding all
key fields with string or integer values; anything else raises
:class:`CompactionError` naming the 1-based line number.  Surviving lines are
emitted verbatim (minus surrounding whitespace), so compaction never
re-serializes or reorders fields within a record.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

KeyValue = str | int
RecordKey = tuple[KeyValue, ...]


class CompactionError(ValueError):
    """Raised for invalid options or malformed log lines."""

    def __init__(self, message: str, line_number: int | None = None) -> None:
        self.line_number = line_number
        prefix = f"line {line_number}: " if line_number is not None else ""
        super().__init__(prefix + message)


@dataclass(frozen=True)
class CompactionResult:
    """Outcome of compacting one log.

    ``lines`` and ``records`` are parallel tuples of the surviving entries in
    log order.  ``superseded`` counts records replaced by a later record for
    the same key, ``deleted`` counts records removed by tombstones (tombstones
    included), and ``blank_lines`` counts skipped empty lines.
    """

    lines: tuple[str, ...]
    records: tuple[dict[str, Any], ...]
    lines_read: int
    blank_lines: int
    superseded: int
    deleted: int

    @property
    def kept(self) -> int:
        return len(self.lines)

    def to_jsonl(self) -> str:
        """Render the surviving lines as JSONL text with a trailing newline."""
        return "".join(f"{line}\n" for line in self.lines)


def compact_jsonl(
    text: str,
    key_fields: str | Sequence[str] = "key",
    *,
    tombstone_field: str | None = None,
) -> CompactionResult:
    """Compact JSONL ``text``; see :func:`compact_lines`."""
    if not isinstance(text, str):
        raise CompactionError("text must be a string")
    return compact_lines(text.splitlines(), key_fields, tombstone_field=tombstone_field)


def compact_lines(
    lines: Iterable[str],
    key_fields: str | Sequence[str] = "key",
    *,
    tombstone_field: str | None = None,
) -> CompactionResult:
    """Keep the latest record per key from ``lines``, preserving log order.

    ``key_fields`` names the top-level field (or fields, for a composite key)
    that identify a record.  ``tombstone_field`` optionally names a boolean
    field that marks a record as a deletion of its key.
    """
    fields = _normalize_key_fields(key_fields)
    if tombstone_field is not None:
        if not isinstance(tombstone_field, str) or not tombstone_field:
            raise CompactionError("tombstone_field must be a non-empty string")
        if tombstone_field in fields:
            raise CompactionError("tombstone_field must not be a key field")

    # Maps each key to the index of its latest live entry in ``entries``.
    latest: dict[RecordKey, int] = {}
    entries: list[tuple[str, dict[str, Any]]] = []
    lines_read = blank_lines = superseded = deleted = 0

    for line_number, raw in enumerate(lines, start=1):
        if not isinstance(raw, str):
            raise CompactionError("log line must be a string", line_number)
        lines_read += 1
        line = raw.strip()
        if not line:
            blank_lines += 1
            continue
        record = _parse_record(line, line_number)
        key = _record_key(record, fields, line_number)
        is_tombstone = _is_tombstone(record, tombstone_field, line_number)

        previous = latest.pop(key, None)
        if previous is not None:
            if is_tombstone:
                deleted += 1
            else:
                superseded += 1
        if is_tombstone:
            deleted += 1
            continue
        latest[key] = len(entries)
        entries.append((line, record))

    survivors = sorted(latest.values())
    return CompactionResult(
        lines=tuple(entries[index][0] for index in survivors),
        records=tuple(entries[index][1] for index in survivors),
        lines_read=lines_read,
        blank_lines=blank_lines,
        superseded=superseded,
        deleted=deleted,
    )


def _normalize_key_fields(key_fields: str | Sequence[str]) -> tuple[str, ...]:
    fields = (key_fields,) if isinstance(key_fields, str) else tuple(key_fields)
    if not fields:
        raise CompactionError("key_fields must name at least one field")
    for field in fields:
        if not isinstance(field, str) or not field:
            raise CompactionError("key_fields must be non-empty strings")
    if len(set(fields)) != len(fields):
        raise CompactionError("key_fields must not repeat a field")
    return fields


def _reject_constant(name: str) -> Any:
    raise ValueError(f"non-finite number {name} is not valid JSON")


def _parse_record(line: str, line_number: int) -> dict[str, Any]:
    try:
        record = json.loads(line, parse_constant=_reject_constant)
    except ValueError as exc:
        raise CompactionError(f"invalid JSON: {exc}", line_number) from None
    if not isinstance(record, dict):
        raise CompactionError(
            f"expected a JSON object, got {type(record).__name__}", line_number
        )
    return record


def _record_key(
    record: dict[str, Any], fields: tuple[str, ...], line_number: int
) -> RecordKey:
    values: list[KeyValue] = []
    for field in fields:
        if field not in record:
            raise CompactionError(f"missing key field {field!r}", line_number)
        value = record[field]
        # bool is an int subclass; reject it so ``true`` never aliases ``1``.
        if isinstance(value, bool) or not isinstance(value, (str, int)):
            raise CompactionError(
                f"key field {field!r} must be a string or integer", line_number
            )
        values.append(value)
    return tuple(values)


def _is_tombstone(
    record: dict[str, Any], tombstone_field: str | None, line_number: int
) -> bool:
    if tombstone_field is None or tombstone_field not in record:
        return False
    value = record[tombstone_field]
    if not isinstance(value, bool):
        raise CompactionError(
            f"tombstone field {tombstone_field!r} must be a boolean", line_number
        )
    return value
