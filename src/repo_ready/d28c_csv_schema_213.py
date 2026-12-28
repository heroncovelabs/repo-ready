"""CSV schema validation (variant d28c-213).

A :class:`Schema` lists the expected columns, each with a value type and a
``required`` flag.  :func:`validate_csv` parses CSV text with the standard
library, checks the header row against the schema, coerces every cell to its
column type and returns a :class:`ValidationReport` holding the coerced rows
and a deterministic list of :class:`RowError` entries.

Record numbers are 1-based and count CSV records, so the header is record 1
and the first data row is record 2.  Blank records are skipped but still
counted.  Errors are ordered by record number, then by column position in the
header (header-level errors about absent columns follow schema order).  Error
messages name the column but never echo cell values.
"""

from __future__ import annotations

import csv
import io
import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Union

Value = Union[str, int, float, bool, None]

COLUMN_TYPES = ("str", "int", "float", "bool")
HEADER_RECORD = 1

_INT_RE = re.compile(r"^[+-]?\d+$")
_TRUE_WORDS = frozenset({"true", "yes", "1"})
_FALSE_WORDS = frozenset({"false", "no", "0"})


@dataclass(frozen=True)
class ColumnSpec:
    """One expected column.

    ``required`` columns must appear in the header and have a non-empty value
    in every row.  Optional columns may be absent; empty cells become ``None``.
    """

    name: str
    type: str = "str"
    required: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise TypeError("column name must be a str")
        if not self.name.strip():
            raise ValueError("column name must be non-empty")
        if self.name != self.name.strip():
            raise ValueError("column name must not have surrounding whitespace")
        if not isinstance(self.type, str):
            raise TypeError("column type must be a str")
        if self.type not in COLUMN_TYPES:
            raise ValueError(f"column type must be one of {', '.join(COLUMN_TYPES)}")
        if not isinstance(self.required, bool):
            raise TypeError("column required flag must be a bool")


@dataclass(frozen=True)
class Schema:
    """An ordered set of uniquely named columns."""

    columns: tuple[ColumnSpec, ...]
    allow_extra_columns: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.columns, tuple):
            raise TypeError("schema columns must be a tuple")
        if not self.columns:
            raise ValueError("schema must define at least one column")
        seen: set[str] = set()
        for column in self.columns:
            if not isinstance(column, ColumnSpec):
                raise TypeError("schema columns must be ColumnSpec instances")
            if column.name in seen:
                raise ValueError(f"duplicate column in schema: {column.name!r}")
            seen.add(column.name)
        if not isinstance(self.allow_extra_columns, bool):
            raise TypeError("allow_extra_columns must be a bool")

    def column(self, name: str) -> ColumnSpec | None:
        for column in self.columns:
            if column.name == name:
                return column
        return None


@dataclass(frozen=True)
class RowError:
    """A single problem found at ``record`` (header is record 1)."""

    record: int
    column: str | None
    code: str
    message: str

    def __str__(self) -> str:
        where = f"record {self.record}"
        if self.column is not None:
            where += f", column {self.column!r}"
        return f"{where}: {self.code}: {self.message}"


@dataclass(frozen=True)
class ValidationReport:
    """Header as read, successfully coerced rows, and all errors found."""

    header: tuple[str, ...]
    rows: tuple[Mapping[str, Value], ...]
    errors: tuple[RowError, ...] = field(default=())

    @property
    def ok(self) -> bool:
        return not self.errors

    def format_errors(self) -> str:
        """Return one line per error, in report order."""
        return "\n".join(str(error) for error in self.errors)


def coerce_value(raw: str, column_type: str) -> Value:
    """Convert ``raw`` to ``column_type``; raise ``ValueError`` if impossible.

    Surrounding whitespace is ignored for non-``str`` types.  Floats must be
    finite and booleans accept ``true/false``, ``yes/no`` and ``1/0`` in any
    case.
    """
    if not isinstance(raw, str):
        raise TypeError("raw value must be a str")
    if column_type not in COLUMN_TYPES:
        raise ValueError(f"column type must be one of {', '.join(COLUMN_TYPES)}")
    return _COERCERS[column_type](raw)


def _coerce_str(raw: str) -> str:
    return raw


def _coerce_int(raw: str) -> int:
    text = raw.strip()
    if not _INT_RE.match(text):
        raise ValueError("expected an integer")
    return int(text)


def _coerce_float(raw: str) -> float:
    text = raw.strip()
    try:
        number = float(text)
    except ValueError:
        raise ValueError("expected a number") from None
    if not math.isfinite(number):
        raise ValueError("expected a finite number")
    return number


def _coerce_bool(raw: str) -> bool:
    text = raw.strip().lower()
    if text in _TRUE_WORDS:
        return True
    if text in _FALSE_WORDS:
        return False
    raise ValueError("expected a boolean")


_COERCERS: dict[str, Callable[[str], Value]] = {
    "str": _coerce_str,
    "int": _coerce_int,
    "float": _coerce_float,
    "bool": _coerce_bool,
}


def validate_header(header: Sequence[str], schema: Schema) -> tuple[RowError, ...]:
    """Check a header row against ``schema``.

    Reports empty, duplicate and unexpected column names in header order,
    followed by missing required columns in schema order.
    """
    _check_schema(schema)
    _check_record(header, "header")
    errors: list[RowError] = []
    seen: set[str] = set()
    for name in header:
        if not name.strip():
            errors.append(RowError(HEADER_RECORD, None, "empty_column_name", "header has an empty column name"))
            continue
        if name in seen:
            errors.append(RowError(HEADER_RECORD, name, "duplicate_column", "column appears more than once"))
            continue
        seen.add(name)
        if schema.column(name) is None and not schema.allow_extra_columns:
            errors.append(RowError(HEADER_RECORD, name, "unexpected_column", "column is not in the schema"))
    for column in schema.columns:
        if column.required and column.name not in seen:
            errors.append(RowError(HEADER_RECORD, column.name, "missing_column", "required column is absent"))
    return tuple(errors)


def validate_rows(records: Sequence[Sequence[str]], schema: Schema) -> ValidationReport:
    """Validate already-split records; the first record is the header."""
    _check_schema(schema)
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise TypeError("records must be a sequence of records")
    for record in records:
        _check_record(record, "record")
    return _validate(iter(records), schema)


def validate_csv(text: str, schema: Schema) -> ValidationReport:
    """Parse CSV ``text`` and validate it against ``schema``.

    A record the CSV parser cannot read (for example an unterminated quote)
    is reported as ``malformed_record`` and parsing stops there.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    _check_schema(schema)
    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    return _validate(reader, schema)


def _validate(records: Iterable[Sequence[str]], schema: Schema) -> ValidationReport:
    errors: list[RowError] = []
    rows: list[Mapping[str, Value]] = []
    number = 0
    header: tuple[str, ...] | None = None
    try:
        for record in records:
            number += 1
            if header is None:
                header = tuple(record)
                if not header:
                    errors.append(RowError(HEADER_RECORD, None, "empty_header", "header row is empty"))
                    return ValidationReport((), (), tuple(errors))
                errors.extend(validate_header(header, schema))
                continue
            if not record:
                continue
            row, row_errors = _validate_record(number, record, header, schema)
            errors.extend(row_errors)
            if row is not None:
                rows.append(row)
    except csv.Error:
        errors.append(RowError(number + 1, None, "malformed_record", "record could not be parsed as CSV"))
    if header is None and not errors:
        errors.append(RowError(HEADER_RECORD, None, "empty_input", "input has no header row"))
    return ValidationReport(header or (), tuple(rows), tuple(errors))


def _validate_record(
    number: int,
    record: Sequence[str],
    header: tuple[str, ...],
    schema: Schema,
) -> tuple[dict[str, Value] | None, list[RowError]]:
    if len(record) != len(header):
        message = f"expected {len(header)} fields, found {len(record)}"
        return None, [RowError(number, None, "field_count", message)]

    errors: list[RowError] = []
    cells: dict[str, str] = {}
    for name, raw in zip(header, record):
        cells.setdefault(name, raw)

    row: dict[str, Value] = {}
    ordered = sorted(schema.columns, key=lambda column: _position(header, column.name))
    for column in ordered:
        raw = cells.get(column.name)
        if raw is None or not raw.strip():
            if column.required and raw is not None:
                errors.append(RowError(number, column.name, "missing_value", "required value is empty"))
            row[column.name] = None
            continue
        try:
            row[column.name] = _COERCERS[column.type](raw)
        except ValueError as exc:
            errors.append(RowError(number, column.name, f"invalid_{column.type}", str(exc)))
    return (None if errors else row), errors


def _position(header: tuple[str, ...], name: str) -> int:
    return header.index(name) if name in header else len(header)


def _check_schema(schema: object) -> None:
    if not isinstance(schema, Schema):
        raise TypeError("schema must be a Schema")


def _check_record(record: object, label: str) -> None:
    if isinstance(record, (str, bytes)) or not isinstance(record, Sequence):
        raise TypeError(f"{label} must be a sequence of str")
    if not all(isinstance(cell, str) for cell in record):
        raise TypeError(f"{label} cells must be str")
