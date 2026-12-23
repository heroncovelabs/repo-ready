"""Validate RFC-4180 CSV rows against declarative column type schemas.

A schema maps column names to one of :data:`SUPPORTED_TYPES`:

- ``"int"``: optional sign followed by ASCII digits (``-12``, ``+3``).
- ``"decimal"``: optional sign, digits with an optional fractional part
  (``1.5``, ``.5``, ``3.``); ``NaN`` and ``Infinity`` are rejected.
- ``"bool"``: ``true`` or ``false`` (case-insensitive).
- ``"date"``: ISO 8601 calendar date ``YYYY-MM-DD``.

The first record is the header.  Data rows are numbered from ``1`` (the header
is not counted).  Every problem is reported as a :class:`CellError`; the result
is ordered by row, then by schema column order, so output is deterministic.
Malformed CSV, a missing or duplicated header, and an invalid schema raise
``ValueError`` rather than producing partial results.
"""

from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass
from datetime import date
from typing import Mapping

SUPPORTED_TYPES: tuple[str, ...] = ("int", "decimal", "bool", "date")

_INT_RE = re.compile(r"[+-]?[0-9]+")
_DECIMAL_RE = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_BOOL_VALUES = frozenset({"true", "false"})


@dataclass(frozen=True)
class CellError:
    """A single validation failure.

    ``column`` is ``None`` for row-level errors (wrong field count), in which
    case ``value`` is ``None`` as well.
    """

    row: int
    column: str | None
    value: str | None
    message: str


def _check_value(value: str, column_type: str) -> str | None:
    """Return an error message for ``value``, or ``None`` when it is valid."""
    if value == "":
        return "empty value"
    if column_type == "int":
        return None if _INT_RE.fullmatch(value) else "expected int"
    if column_type == "decimal":
        return None if _DECIMAL_RE.fullmatch(value) else "expected decimal"
    if column_type == "bool":
        return None if value.lower() in _BOOL_VALUES else "expected bool (true/false)"
    # column_type == "date"; the schema has already been checked.
    if not _DATE_RE.fullmatch(value):
        return "expected ISO date YYYY-MM-DD"
    try:
        date.fromisoformat(value)
    except ValueError:
        return "invalid ISO date"
    return None


def _validate_schema(schema: Mapping[str, str]) -> None:
    if not isinstance(schema, Mapping):
        raise TypeError("schema must be a mapping of column name to type")
    if not schema:
        raise ValueError("schema must declare at least one column")
    for name, column_type in schema.items():
        if column_type not in SUPPORTED_TYPES:
            raise ValueError(f"unsupported type {column_type!r} for column {name!r}")


def validate_csv_rows(text: str, schema: Mapping[str, str]) -> list[CellError]:
    """Validate the CSV ``text`` against ``schema`` and return all errors.

    ``text`` must be a string whose first record is the header.  Columns not
    named in ``schema`` are ignored.  Returns an empty list when every data row
    is valid.
    """
    if not isinstance(text, str):
        raise TypeError("CSV input must be a str")
    _validate_schema(schema)

    try:
        records = list(csv.reader(io.StringIO(text, newline=""), strict=True))
    except csv.Error as exc:
        raise ValueError(f"malformed CSV: {exc}") from exc
    if not records:
        raise ValueError("CSV input has no header row")

    header = records[0]
    if len(set(header)) != len(header):
        raise ValueError("CSV header contains duplicate column names")
    missing = [name for name in schema if name not in header]
    if missing:
        raise ValueError(f"schema columns missing from header: {', '.join(missing)}")
    positions = {name: header.index(name) for name in schema}

    errors: list[CellError] = []
    for row_no, record in enumerate(records[1:], start=1):
        if len(record) != len(header):
            errors.append(
                CellError(
                    row=row_no,
                    column=None,
                    value=None,
                    message=f"expected {len(header)} fields, got {len(record)}",
                )
            )
            continue
        for name, column_type in schema.items():
            value = record[positions[name]]
            message = _check_value(value, column_type)
            if message is not None:
                errors.append(CellError(row=row_no, column=name, value=value, message=message))
    return errors
