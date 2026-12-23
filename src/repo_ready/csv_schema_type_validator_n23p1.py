"""Validate RFC 4180 CSV text against a declarative column type schema.

``validate_csv`` parses CSV text with the standard :mod:`csv` module in strict
mode and checks every cell against a sequence of :class:`ColumnSpec` entries.
Supported column types are:

- ``"int"``: ASCII digits with an optional leading ``+`` or ``-``;
- ``"decimal"``: a finite :class:`decimal.Decimal` literal such as ``-1.50`` or
  ``2.5E3`` (``NaN`` and ``Infinity`` are rejected);
- ``"bool"``: ``true``/``false``, ``yes``/``no`` or ``1``/``0``
  (case-insensitive);
- ``"date"``: an ISO 8601 calendar date in ``YYYY-MM-DD`` form.

Values are never stripped: surrounding whitespace makes a cell invalid.  An
empty cell is an error for required columns and becomes ``None`` otherwise.

The first record is a header whose names are matched against the schema by
name, so column order in the file is free.  Errors are collected rather than
raised and carry the 1-based record number (the header is record 1) plus the
1-based column position and name, in file order.  Invalid schemas or arguments
raise :class:`ValueError` or :class:`TypeError`.
"""

from __future__ import annotations

import csv
import io
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Literal

ColumnType = Literal["int", "decimal", "bool", "date"]
CellValue = int | Decimal | bool | date | None

COLUMN_TYPES: tuple[str, ...] = ("int", "decimal", "bool", "date")

_INT_RE = re.compile(r"[+-]?[0-9]+")
_DECIMAL_RE = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_BOOL_VALUES = {
    "true": True,
    "yes": True,
    "1": True,
    "false": False,
    "no": False,
    "0": False,
}


@dataclass(frozen=True)
class ColumnSpec:
    """One schema column: its header ``name``, value ``type`` and requiredness."""

    name: str
    type: ColumnType
    required: bool = True


@dataclass(frozen=True)
class CellError:
    """A validation problem located at a 1-based ``row`` (header is row 1).

    ``column`` and ``column_name`` identify the offending field; both are
    ``None`` for record-level problems such as a wrong field count.
    """

    row: int
    column: int | None
    column_name: str | None
    message: str


@dataclass(frozen=True)
class ValidationResult:
    """Outcome of :func:`validate_csv`.

    ``rows`` holds one ``{column name: parsed value}`` mapping per data record
    that validated cleanly, in file order; ``errors`` lists every problem found.
    """

    rows: tuple[dict[str, CellValue], ...]
    errors: tuple[CellError, ...]

    @property
    def is_valid(self) -> bool:
        return not self.errors


def _parse_int(raw: str) -> int:
    if not _INT_RE.fullmatch(raw):
        raise ValueError(f"invalid int value {raw!r}")
    return int(raw)


def _parse_decimal(raw: str) -> Decimal:
    if not _DECIMAL_RE.fullmatch(raw):
        raise ValueError(f"invalid decimal value {raw!r}")
    try:
        return Decimal(raw)
    except InvalidOperation as exc:  # pragma: no cover - regex guards this
        raise ValueError(f"invalid decimal value {raw!r}") from exc


def _parse_bool(raw: str) -> bool:
    try:
        return _BOOL_VALUES[raw.lower()]
    except KeyError:
        raise ValueError(f"invalid bool value {raw!r}") from None


def _parse_date(raw: str) -> date:
    if not _DATE_RE.fullmatch(raw):
        raise ValueError(f"invalid date value {raw!r}, expected YYYY-MM-DD")
    try:
        return date.fromisoformat(raw)
    except ValueError:
        raise ValueError(f"invalid date value {raw!r}, no such calendar date") from None


_PARSERS: dict[str, Callable[[str], CellValue]] = {
    "int": _parse_int,
    "decimal": _parse_decimal,
    "bool": _parse_bool,
    "date": _parse_date,
}


def parse_value(raw: str, column_type: ColumnType) -> CellValue:
    """Parse one non-empty cell as ``column_type``; raise ``ValueError`` if invalid."""
    if column_type not in _PARSERS:
        raise ValueError(f"unknown column type {column_type!r}")
    return _PARSERS[column_type](raw)


def _check_schema(schema: Sequence[ColumnSpec]) -> None:
    if isinstance(schema, (str, bytes)) or not isinstance(schema, Sequence):
        raise TypeError("schema must be a sequence of ColumnSpec")
    if not schema:
        raise ValueError("schema must declare at least one column")
    seen: set[str] = set()
    for spec in schema:
        if not isinstance(spec, ColumnSpec):
            raise TypeError(f"schema entries must be ColumnSpec, got {type(spec).__name__}")
        if not isinstance(spec.name, str) or not spec.name:
            raise ValueError("column names must be non-empty strings")
        if spec.type not in COLUMN_TYPES:
            raise ValueError(f"column {spec.name!r} has unknown type {spec.type!r}")
        if spec.name in seen:
            raise ValueError(f"duplicate column name {spec.name!r} in schema")
        seen.add(spec.name)


def _check_header(header: list[str], schema: Sequence[ColumnSpec]) -> list[CellError]:
    errors: list[CellError] = []
    known = {spec.name for spec in schema}
    seen: set[str] = set()
    for index, name in enumerate(header, start=1):
        if name in seen:
            errors.append(CellError(1, index, name, f"duplicate header column {name!r}"))
        elif name not in known:
            errors.append(CellError(1, index, name, f"unknown header column {name!r}"))
        seen.add(name)
    for spec in schema:
        if spec.name not in seen:
            errors.append(CellError(1, None, spec.name, f"missing header column {spec.name!r}"))
    return errors


def validate_csv(text: str, schema: Sequence[ColumnSpec]) -> ValidationResult:
    """Validate CSV ``text`` (header plus data records) against ``schema``.

    Header problems (unknown, duplicate or missing columns) are reported on
    row 1 and stop validation of data records.  Malformed CSV quoting is
    reported as a record-level error and stops parsing at that record.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")
    _check_schema(schema)

    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    errors: list[CellError] = []
    rows: list[dict[str, CellValue]] = []
    specs: list[ColumnSpec] = []
    record = 0
    try:
        for record, fields in enumerate(reader, start=1):
            if record == 1:
                errors.extend(_check_header(fields, schema))
                if errors:
                    break
                by_name = {spec.name: spec for spec in schema}
                specs = [by_name[name] for name in fields]
                continue
            if len(fields) != len(specs):
                errors.append(
                    CellError(
                        record,
                        None,
                        None,
                        f"expected {len(specs)} fields, got {len(fields)}",
                    )
                )
                continue
            row_errors, values = _validate_record(record, fields, specs)
            errors.extend(row_errors)
            if not row_errors:
                rows.append(values)
    except csv.Error as exc:
        errors.append(CellError(record + 1, None, None, f"malformed CSV: {exc}"))
    if record == 0 and not errors:
        errors.append(CellError(1, None, None, "missing header record"))
    return ValidationResult(rows=tuple(rows), errors=tuple(errors))


def _validate_record(
    record: int, fields: list[str], specs: list[ColumnSpec]
) -> tuple[list[CellError], dict[str, CellValue]]:
    errors: list[CellError] = []
    values: dict[str, CellValue] = {}
    for index, (raw, spec) in enumerate(zip(fields, specs), start=1):
        if raw == "":
            if spec.required:
                errors.append(CellError(record, index, spec.name, "required value is missing"))
            values[spec.name] = None
            continue
        try:
            values[spec.name] = parse_value(raw, spec.type)
        except ValueError as exc:
            errors.append(CellError(record, index, spec.name, str(exc)))
    return errors, values
