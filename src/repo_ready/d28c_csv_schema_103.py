"""Validate CSV text against a declared column schema (variant d28c-103).

Pure standard library.  A :class:`CsvSchema` lists :class:`ColumnSpec`
entries, each with a name, a type (``str``, ``int``, ``float`` or ``bool``)
and whether it is required:

- a required column must appear in the header and every cell must be filled;
- an optional column may be absent from the header, and its empty cells
  coerce to ``None``.

:func:`validate_csv` checks the header row first.  Header problems (blank or
duplicate names, missing required columns, unexpected columns unless
``allow_extra`` is set) are reported against row 1 and stop validation.
Otherwise each data record is checked for its field count and each cell is
coerced to its column type.  Rows are numbered by CSV record, the header being
row 1; blank records are skipped but still counted.  Errors are reported in
row order, then schema column order, so the output is deterministic.
"""

from __future__ import annotations

import csv
import io
import math
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

__all__ = [
    "COLUMN_TYPES",
    "ColumnSpec",
    "CsvSchema",
    "RowError",
    "ValidationReport",
    "coerce_value",
    "format_report",
    "validate_csv",
    "validate_header",
]

#: Supported column types.
COLUMN_TYPES = ("str", "int", "float", "bool")

HEADER_ROW = 1

_BOM = "\N{BYTE ORDER MARK}"
_INT_RE = re.compile(r"[+-]?\d+")
_TRUE_WORDS = frozenset({"true", "yes", "1"})
_FALSE_WORDS = frozenset({"false", "no", "0"})

Value = str | int | float | bool | None


@dataclass(frozen=True)
class ColumnSpec:
    """One expected column: its header name, value type and requiredness."""

    name: str
    type: str = "str"
    required: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("column name must be a non-empty string")
        if self.name != self.name.strip():
            raise ValueError(f"column name {self.name!r} has surrounding whitespace")
        if self.type not in COLUMN_TYPES:
            raise ValueError(f"column {self.name!r} has unsupported type {self.type!r}")
        if not isinstance(self.required, bool):
            raise TypeError(f"column {self.name!r} required flag must be a bool")


@dataclass(frozen=True)
class CsvSchema:
    """An ordered set of uniquely named columns."""

    columns: tuple[ColumnSpec, ...]
    allow_extra: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.columns, tuple):
            raise TypeError("columns must be a tuple of ColumnSpec")
        if not self.columns:
            raise ValueError("schema must declare at least one column")
        seen: set[str] = set()
        for column in self.columns:
            if not isinstance(column, ColumnSpec):
                raise TypeError(f"expected ColumnSpec, got {type(column).__name__}")
            if column.name in seen:
                raise ValueError(f"duplicate column {column.name!r} in schema")
            seen.add(column.name)
        if not isinstance(self.allow_extra, bool):
            raise TypeError("allow_extra must be a bool")


@dataclass(frozen=True)
class RowError:
    """A problem found at a CSV row; ``column`` is ``""`` for whole-row errors."""

    row: int
    column: str
    code: str
    message: str


@dataclass(frozen=True)
class ValidationReport:
    """Outcome of :func:`validate_csv`.

    ``rows`` holds the coerced values of every data row that had no errors,
    keyed by schema column name.
    """

    header: tuple[str, ...]
    rows: tuple[dict[str, Value], ...] = ()
    errors: tuple[RowError, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.errors


def coerce_value(raw: str, column_type: str) -> Value:
    """Coerce one cell to ``column_type``; raise ``ValueError`` if it does not fit.

    Surrounding whitespace is ignored for non-``str`` types.
    """
    if not isinstance(raw, str):
        raise TypeError("raw value must be a string")
    if column_type == "str":
        return raw
    text = raw.strip()
    if column_type == "int":
        if not _INT_RE.fullmatch(text):
            raise ValueError(f"{raw!r} is not an integer")
        return int(text)
    if column_type == "float":
        try:
            number = float(text)
        except ValueError:
            raise ValueError(f"{raw!r} is not a number") from None
        if not math.isfinite(number):
            raise ValueError(f"{raw!r} is not a finite number")
        return number
    if column_type == "bool":
        word = text.lower()
        if word in _TRUE_WORDS:
            return True
        if word in _FALSE_WORDS:
            return False
        raise ValueError(f"{raw!r} is not a boolean")
    raise ValueError(f"unsupported column type {column_type!r}")


def validate_header(header: Sequence[str], schema: CsvSchema) -> tuple[RowError, ...]:
    """Check a header row against ``schema``; names are compared stripped."""
    if isinstance(header, str) or not all(isinstance(name, str) for name in header):
        raise TypeError("header must be a sequence of strings")
    if not isinstance(schema, CsvSchema):
        raise TypeError("schema must be a CsvSchema")

    def error(column: str, code: str, message: str) -> RowError:
        return RowError(HEADER_ROW, column, code, message)

    names = [name.strip() for name in header]
    if not names:
        return (error("", "empty_header", "header row is missing"),)

    errors: list[RowError] = []
    seen: set[str] = set()
    for position, name in enumerate(names, start=1):
        if not name:
            errors.append(error("", "blank_column", f"header field {position} is blank"))
        elif name in seen:
            errors.append(error(name, "duplicate_column", f"column {name!r} appears more than once"))
        seen.add(name)
    for column in schema.columns:
        if column.required and column.name not in seen:
            errors.append(error(column.name, "missing_column", f"required column {column.name!r} is missing"))
    if not schema.allow_extra:
        known = {column.name for column in schema.columns}
        for name in dict.fromkeys(names):
            if name and name not in known:
                errors.append(error(name, "unexpected_column", f"column {name!r} is not in the schema"))
    return tuple(errors)


def validate_csv(text: str, schema: CsvSchema) -> ValidationReport:
    """Parse ``text`` as CSV and validate it against ``schema``."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if not isinstance(schema, CsvSchema):
        raise TypeError("schema must be a CsvSchema")

    records = _read_records(text.removeprefix(_BOM))
    try:
        _, raw_header = next(records)
    except StopIteration:
        return ValidationReport(header=(), errors=validate_header((), schema))
    except _MalformedRecord as exc:
        return ValidationReport(header=(), errors=(exc.error,))

    header = tuple(name.strip() for name in raw_header)
    header_errors = validate_header(header, schema)
    if header_errors:
        return ValidationReport(header=header, errors=header_errors)

    positions = {name: index for index, name in enumerate(header)}
    rows: list[dict[str, Value]] = []
    errors: list[RowError] = []
    try:
        for row_number, record in records:
            if not record:
                continue
            if len(record) != len(header):
                message = f"expected {len(header)} fields, found {len(record)}"
                errors.append(RowError(row_number, "", "field_count", message))
                continue
            values, row_errors = _check_record(row_number, record, positions, schema)
            if row_errors:
                errors.extend(row_errors)
            else:
                rows.append(values)
    except _MalformedRecord as exc:
        errors.append(exc.error)
    return ValidationReport(header=header, rows=tuple(rows), errors=tuple(errors))


def format_report(report: ValidationReport) -> str:
    """Render ``report`` errors as one ``row N [column] code: message`` line each."""
    if not isinstance(report, ValidationReport):
        raise TypeError("report must be a ValidationReport")
    if report.ok:
        return f"OK: {len(report.rows)} row(s) valid\n"
    lines = [f"{len(report.errors)} error(s):"]
    for error in report.errors:
        where = f"row {error.row}" + (f" [{error.column}]" if error.column else "")
        lines.append(f"{where} {error.code}: {error.message}")
    return "\n".join(lines) + "\n"


class _MalformedRecord(Exception):
    def __init__(self, error: RowError) -> None:
        super().__init__(error.message)
        self.error = error


def _read_records(text: str) -> Iterator[tuple[int, list[str]]]:
    """Yield ``(row_number, fields)`` pairs; raise ``_MalformedRecord`` on bad CSV."""
    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    row_number = 0
    while True:
        row_number += 1
        try:
            record = next(reader)
        except StopIteration:
            return
        except csv.Error as exc:
            raise _MalformedRecord(RowError(row_number, "", "malformed", str(exc))) from None
        yield row_number, record


def _check_record(
    row_number: int,
    record: list[str],
    positions: dict[str, int],
    schema: CsvSchema,
) -> tuple[dict[str, Value], list[RowError]]:
    values: dict[str, Value] = {}
    errors: list[RowError] = []
    for column in schema.columns:
        if column.name not in positions:
            values[column.name] = None
            continue
        raw = record[positions[column.name]]
        if not raw.strip():
            if column.required:
                errors.append(RowError(row_number, column.name, "missing_value", "required value is empty"))
            values[column.name] = None
            continue
        try:
            values[column.name] = coerce_value(raw, column.type)
        except ValueError as exc:
            errors.append(RowError(row_number, column.name, f"invalid_{column.type}", str(exc)))
    return values, errors
