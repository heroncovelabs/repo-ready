"""Validate CSV header rows, required columns, type coercions and row errors.

Pure standard library.  :func:`validate_csv_text` parses CSV text against a
sequence of :class:`ColumnSpec` objects and returns a
:class:`CsvValidationReport` holding the valid records and the row-level
errors.  Nothing is raised for bad data; only wrong argument types or values
raise (``TypeError`` / ``ValueError``).

Rules:

- The first record is the header.  Names are compared after stripping
  whitespace.  Blank names and duplicate names are errors.
- Every required column must appear in the header.  Columns not named in the
  schema are ignored.
- Blank records (no fields and no text) are skipped.
- A data record whose field count differs from the header is an error.
- An empty value is ``None`` for an optional column and an error for a
  required one.
- Values are coerced to the column ``kind``: ``str``, ``int``, ``float`` or
  ``bool``.  Failed coercions are errors.

Errors are sorted by line, then by column position, then by message, so the
output is deterministic.
"""

from __future__ import annotations

import csv
import io
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "KINDS",
    "ColumnSpec",
    "CsvRecord",
    "CsvRowError",
    "CsvValidationReport",
    "coerce_value",
    "validate_csv_text",
]

KINDS: tuple[str, ...] = ("str", "int", "float", "bool")

_INT_RE = re.compile(r"[+-]?[0-9]+")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_TRUE = frozenset({"true", "yes", "1"})
_FALSE = frozenset({"false", "no", "0"})


@dataclass(frozen=True)
class ColumnSpec:
    """A column in the schema: its name, value kind and whether it is required."""

    name: str
    kind: str = "str"
    required: bool = True

    def __post_init__(self) -> None:
        if type(self.name) is not str:
            raise TypeError("ColumnSpec.name must be a str")
        if not self.name.strip():
            raise ValueError("ColumnSpec.name must not be blank")
        if type(self.kind) is not str:
            raise TypeError("ColumnSpec.kind must be a str")
        if self.kind not in KINDS:
            raise ValueError(f"unknown kind {self.kind!r}; expected one of {KINDS}")
        if type(self.required) is not bool:
            raise TypeError("ColumnSpec.required must be a bool")
        object.__setattr__(self, "name", self.name.strip())


@dataclass(frozen=True)
class CsvRowError:
    """One validation problem.  ``column`` is ``None`` for record-level problems."""

    line: int
    column: str | None
    message: str


@dataclass(frozen=True)
class CsvRecord:
    """A valid data record: its 1-based line number and the coerced values."""

    line: int
    values: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CsvValidationReport:
    """Result of :func:`validate_csv_text`."""

    columns: tuple[str, ...]
    records: tuple[CsvRecord, ...]
    errors: tuple[CsvRowError, ...]

    @property
    def ok(self) -> bool:
        return not self.errors


def coerce_value(value: str, kind: str) -> Any:
    """Coerce a non-empty string to ``kind``; raise ``ValueError`` if impossible."""
    if type(value) is not str:
        raise TypeError("value must be a str")
    if type(kind) is not str:
        raise TypeError("kind must be a str")
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}; expected one of {KINDS}")
    text = value.strip()
    if kind == "str":
        return value
    if kind == "int":
        if not _INT_RE.fullmatch(text):
            raise ValueError(f"not an integer: {value!r}")
        return int(text)
    if kind == "float":
        if not _FLOAT_RE.fullmatch(text):
            raise ValueError(f"not a number: {value!r}")
        number = float(text)
        if not math.isfinite(number):
            raise ValueError(f"number out of range: {value!r}")
        return number
    lowered = text.lower()
    if lowered in _TRUE:
        return True
    if lowered in _FALSE:
        return False
    raise ValueError(f"not a boolean: {value!r}")


def _check_schema(schema: Any) -> tuple[ColumnSpec, ...]:
    if isinstance(schema, (str, bytes)) or not isinstance(schema, Sequence):
        raise TypeError("schema must be a sequence of ColumnSpec")
    specs = tuple(schema)
    seen: set[str] = set()
    for spec in specs:
        if not isinstance(spec, ColumnSpec):
            raise TypeError("schema must contain only ColumnSpec items")
        if spec.name in seen:
            raise ValueError(f"duplicate schema column {spec.name!r}")
        seen.add(spec.name)
    return specs


def _check_delimiter(delimiter: Any) -> str:
    if type(delimiter) is not str:
        raise TypeError("delimiter must be a str")
    if len(delimiter) != 1 or delimiter in "\r\n\"":
        raise ValueError("delimiter must be one character other than CR, LF or quote")
    return delimiter


def validate_csv_text(
    text: Any,
    schema: Any,
    *,
    delimiter: Any = ",",
) -> CsvValidationReport:
    """Validate CSV ``text`` against ``schema`` and report row-level errors."""
    if type(text) is not str:
        raise TypeError("text must be a str")
    specs = _check_schema(schema)
    delim = _check_delimiter(delimiter)

    errors: list[CsvRowError] = []
    records: list[CsvRecord] = []
    reader = csv.reader(io.StringIO(text), delimiter=delim, strict=True)

    header: list[str] | None = None
    header_line = 1
    try:
        for row in reader:
            if not row or (len(row) == 1 and not row[0].strip()):
                continue
            if header is None:
                header = [cell.strip() for cell in row]
                header_line = reader.line_num
                break
    except csv.Error as exc:
        errors.append(CsvRowError(reader.line_num, None, f"malformed CSV: {exc}"))
        return _finish([], records, errors)

    if header is None:
        errors.append(CsvRowError(1, None, "missing header row"))
        return _finish([], records, errors)

    columns = tuple(header)
    header_ok = True
    index: dict[str, int] = {}
    for position, name in enumerate(header):
        if not name:
            header_ok = False
            errors.append(CsvRowError(header_line, name or None, "blank header name"))
        elif name in index:
            header_ok = False
            errors.append(CsvRowError(header_line, name, "duplicate header name"))
        else:
            index[name] = position
    for spec in specs:
        if spec.required and spec.name not in index:
            header_ok = False
            errors.append(
                CsvRowError(header_line, spec.name, "missing required column")
            )
    if not header_ok:
        return _finish(list(columns), records, errors)

    column_pos = {spec.name: index.get(spec.name, -1) for spec in specs}
    try:
        for row in reader:
            line = reader.line_num
            if not row or (len(row) == 1 and not row[0].strip()):
                continue
            if len(row) != len(header):
                errors.append(
                    CsvRowError(
                        line,
                        None,
                        f"expected {len(header)} fields, got {len(row)}",
                    )
                )
                continue
            values: dict[str, Any] = {}
            row_ok = True
            for spec in specs:
                if spec.name not in index:
                    values[spec.name] = None
                    continue
                raw = row[column_pos[spec.name]]
                if not raw.strip():
                    if spec.required:
                        row_ok = False
                        errors.append(
                            CsvRowError(line, spec.name, "required value is empty")
                        )
                    values[spec.name] = None
                    continue
                try:
                    values[spec.name] = coerce_value(raw, spec.kind)
                except ValueError as exc:
                    row_ok = False
                    errors.append(CsvRowError(line, spec.name, str(exc)))
            if row_ok:
                records.append(CsvRecord(line, values))
    except csv.Error as exc:
        errors.append(CsvRowError(reader.line_num, None, f"malformed CSV: {exc}"))

    return _finish(list(columns), records, errors)


def _finish(
    columns: list[str],
    records: list[CsvRecord],
    errors: list[CsvRowError],
) -> CsvValidationReport:
    order = {name: position for position, name in enumerate(columns)}
    errors.sort(
        key=lambda e: (
            e.line,
            -1 if e.column is None else order.get(e.column, len(columns)),
            e.message,
        )
    )
    return CsvValidationReport(
        columns=tuple(columns),
        records=tuple(records),
        errors=tuple(errors),
    )
