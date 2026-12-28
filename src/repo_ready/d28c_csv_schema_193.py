"""Deterministic CSV schema validation (variant d28c-193).

A :class:`Schema` describes the columns a CSV document must (or may) carry
and the type each column's values are coerced to.  :func:`validate_csv`
parses CSV text and :func:`validate_rows` validates already-split records;
both return a :class:`ValidationReport` holding the coerced rows and a list
of :class:`RowError` entries.

Conventions:

- Rows are numbered by CSV record, starting at 1 for the header row, so the
  first data row is row 2.  Blank records (empty lines) are skipped but
  still counted.
- Header names have surrounding whitespace and a leading byte-order mark
  removed before they are matched against the schema.
- Any header error (empty input, blank or duplicate names, missing required
  columns, unexpected columns) stops validation before data rows are read.
- A data row whose field count differs from the header is reported once as
  ``field_count`` and its cells are not inspected.
- Values are stripped of surrounding whitespace.  An empty value becomes
  ``None`` for a nullable column and is an ``empty_value`` error otherwise.
- Errors are ordered by row, then by header position, so reports are
  identical for identical input.

Only the standard library is used.
"""

from __future__ import annotations

import csv
import io
import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "COLUMN_TYPES",
    "ColumnSpec",
    "RowError",
    "Schema",
    "ValidationReport",
    "validate_csv",
    "validate_header",
    "validate_rows",
]

COLUMN_TYPES: frozenset[str] = frozenset({"str", "int", "float", "bool"})

_HEADER_ROW = 1
_BOM = "\N{BYTE ORDER MARK}"
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
_TRUE_VALUES = frozenset({"true", "yes", "1"})
_FALSE_VALUES = frozenset({"false", "no", "0"})
_NUMERIC_TYPES = frozenset({"int", "float"})

Value = str | int | float | bool | None


def _check_bool(name: str, value: object) -> None:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, got {type(value).__name__}")


def _check_bound(name: str, value: object) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be an int, float or None")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")


@dataclass(frozen=True)
class ColumnSpec:
    """One expected column.

    ``required`` means the column must appear in the header; ``nullable``
    means its values may be empty.  ``min_value``/``max_value`` are inclusive
    bounds and only apply to ``int`` and ``float`` columns.
    """

    name: str
    type: str = "str"
    required: bool = True
    nullable: bool = False
    min_value: int | float | None = None
    max_value: int | float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise TypeError("column name must be a str")
        if not self.name.strip() or self.name != self.name.strip():
            raise ValueError(
                f"column name must be non-blank without surrounding whitespace: "
                f"{self.name!r}"
            )
        if not isinstance(self.type, str) or self.type not in COLUMN_TYPES:
            raise ValueError(
                f"column {self.name!r} has unknown type {self.type!r}; "
                f"expected one of {sorted(COLUMN_TYPES)}"
            )
        _check_bool("required", self.required)
        _check_bool("nullable", self.nullable)
        _check_bound("min_value", self.min_value)
        _check_bound("max_value", self.max_value)
        has_bounds = self.min_value is not None or self.max_value is not None
        if has_bounds and self.type not in _NUMERIC_TYPES:
            raise ValueError(
                f"column {self.name!r}: bounds only apply to int and float columns"
            )
        if (
            self.min_value is not None
            and self.max_value is not None
            and self.min_value > self.max_value
        ):
            raise ValueError(
                f"column {self.name!r}: min_value exceeds max_value"
            )


@dataclass(frozen=True)
class Schema:
    """An ordered set of column specs.

    With ``allow_extra_columns`` header names outside the schema are accepted
    and their values ignored; otherwise they are ``unexpected_column`` errors.
    """

    columns: tuple[ColumnSpec, ...]
    allow_extra_columns: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.columns, tuple):
            raise TypeError("columns must be a tuple of ColumnSpec")
        if not self.columns:
            raise ValueError("schema must define at least one column")
        seen: set[str] = set()
        for column in self.columns:
            if not isinstance(column, ColumnSpec):
                raise TypeError("columns must be a tuple of ColumnSpec")
            if column.name in seen:
                raise ValueError(f"duplicate column in schema: {column.name!r}")
            seen.add(column.name)
        _check_bool("allow_extra_columns", self.allow_extra_columns)

    def column(self, name: str) -> ColumnSpec | None:
        """Return the spec named ``name``, or ``None`` if there is none."""
        for column in self.columns:
            if column.name == name:
                return column
        return None


@dataclass(frozen=True)
class RowError:
    """A single validation problem; ``column`` is ``None`` for row-level ones."""

    row: int
    column: str | None
    code: str
    message: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "row": self.row,
            "column": self.column,
            "code": self.code,
            "message": self.message,
        }


@dataclass(frozen=True)
class ValidationReport:
    """Outcome of a validation run.

    ``rows`` holds one dict per valid data row, keyed by schema column name in
    schema order; optional columns absent from the header map to ``None``.
    ``rows_checked`` counts non-blank data records, valid or not.
    """

    header: tuple[str, ...]
    rows: tuple[dict[str, Value], ...]
    errors: tuple[RowError, ...]
    rows_checked: int = 0
    invalid_rows: tuple[int, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.errors

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "header": list(self.header),
            "rows_checked": self.rows_checked,
            "valid_rows": len(self.rows),
            "invalid_rows": list(self.invalid_rows),
            "errors": [error.as_dict() for error in self.errors],
        }


def _check_schema(schema: object) -> None:
    if not isinstance(schema, Schema):
        raise TypeError("schema must be a Schema")


def _check_record(record: object, index: int) -> list[str]:
    if isinstance(record, (str, bytes)) or not isinstance(record, Sequence):
        raise TypeError(f"record {index} must be a sequence of str")
    for cell in record:
        if not isinstance(cell, str):
            raise TypeError(f"record {index} must contain only str values")
    return list(record)


def _normalize_header(header: Sequence[str]) -> tuple[str, ...]:
    names = [name.strip() for name in header]
    if names and names[0].startswith(_BOM):
        names[0] = names[0][len(_BOM):].strip()
    return tuple(names)


def validate_header(header: Sequence[str], schema: Schema) -> list[RowError]:
    """Return the errors for a header row, in header order then schema order."""
    _check_schema(schema)
    names = _normalize_header(_check_record(header, _HEADER_ROW))
    errors: list[RowError] = []
    if not names or names == ("",):
        return [RowError(_HEADER_ROW, None, "empty_header", "header row is empty")]
    seen: set[str] = set()
    for position, name in enumerate(names, start=1):
        if not name:
            errors.append(
                RowError(
                    _HEADER_ROW, None, "blank_column",
                    f"header field {position} is blank",
                )
            )
            continue
        if name in seen:
            errors.append(
                RowError(
                    _HEADER_ROW, name, "duplicate_column",
                    f"column {name!r} appears more than once",
                )
            )
            continue
        seen.add(name)
        if not schema.allow_extra_columns and schema.column(name) is None:
            errors.append(
                RowError(
                    _HEADER_ROW, name, "unexpected_column",
                    f"column {name!r} is not in the schema",
                )
            )
    for column in schema.columns:
        if column.required and column.name not in seen:
            errors.append(
                RowError(
                    _HEADER_ROW, column.name, "missing_column",
                    f"required column {column.name!r} is missing",
                )
            )
    return errors


def _coerce(column: ColumnSpec, raw: str) -> tuple[Value, str | None, str | None]:
    """Return ``(value, error_code, error_message)`` for one cell."""
    text = raw.strip()
    if not text:
        if column.nullable:
            return None, None, None
        return None, "empty_value", f"column {column.name!r} must not be empty"
    value: Value
    if column.type == "str":
        return text, None, None
    if column.type == "bool":
        lowered = text.lower()
        if lowered in _TRUE_VALUES:
            return True, None, None
        if lowered in _FALSE_VALUES:
            return False, None, None
        return None, "invalid_bool", f"{text!r} is not a boolean"
    if column.type == "int":
        if not _INT_RE.fullmatch(text):
            return None, "invalid_int", f"{text!r} is not an integer"
        value = int(text)
    else:
        value = float(text) if _FLOAT_RE.fullmatch(text) else math.nan
        if not math.isfinite(value):
            return None, "invalid_float", f"{text!r} is not a finite number"
    if column.min_value is not None and value < column.min_value:
        return None, "out_of_range", f"{text} is below minimum {column.min_value}"
    if column.max_value is not None and value > column.max_value:
        return None, "out_of_range", f"{text} is above maximum {column.max_value}"
    return value, None, None


def validate_rows(records: Iterable[Sequence[str]], schema: Schema) -> ValidationReport:
    """Validate split CSV records whose first record is the header."""
    _check_schema(schema)
    if isinstance(records, (str, bytes)) or not isinstance(records, Iterable):
        raise TypeError("records must be an iterable of str sequences")
    iterator = iter(records)
    first = next(iterator, None)
    if first is None:
        error = RowError(_HEADER_ROW, None, "empty_input", "input has no header row")
        return ValidationReport(header=(), rows=(), errors=(error,))

    header = _normalize_header(_check_record(first, _HEADER_ROW))
    header_errors = validate_header(header, schema)
    if header_errors:
        return ValidationReport(header=header, rows=(), errors=tuple(header_errors))

    positions = {name: index for index, name in enumerate(header)}
    rows: list[dict[str, Value]] = []
    errors: list[RowError] = []
    invalid_rows: list[int] = []
    rows_checked = 0
    for row_number, record in enumerate(iterator, start=_HEADER_ROW + 1):
        cells = _check_record(record, row_number)
        if not cells:
            continue
        rows_checked += 1
        if len(cells) != len(header):
            errors.append(
                RowError(
                    row_number, None, "field_count",
                    f"expected {len(header)} fields, got {len(cells)}",
                )
            )
            invalid_rows.append(row_number)
            continue
        row_errors: list[tuple[int, RowError]] = []
        values: dict[str, Value] = {}
        for column in schema.columns:
            position = positions.get(column.name)
            if position is None:
                values[column.name] = None
                continue
            value, code, message = _coerce(column, cells[position])
            if code is not None and message is not None:
                row_errors.append(
                    (position, RowError(row_number, column.name, code, message))
                )
            values[column.name] = value
        if row_errors:
            row_errors.sort(key=lambda item: item[0])
            errors.extend(error for _, error in row_errors)
            invalid_rows.append(row_number)
        else:
            rows.append(values)
    return ValidationReport(
        header=header,
        rows=tuple(rows),
        errors=tuple(errors),
        rows_checked=rows_checked,
        invalid_rows=tuple(invalid_rows),
    )


def validate_csv(text: str, schema: Schema, *, delimiter: str = ",") -> ValidationReport:
    """Parse ``text`` as CSV and validate it against ``schema``.

    Unterminated quoted fields and other parser failures are reported as a
    single ``malformed_csv`` error, numbered by physical line, rather than
    raised.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    _check_schema(schema)
    if not isinstance(delimiter, str) or len(delimiter) != 1:
        raise ValueError("delimiter must be a single character")
    if delimiter in "\"\r\n":
        raise ValueError(f"delimiter {delimiter!r} is not allowed")
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, strict=True)
    try:
        records = list(reader)
    except csv.Error as exc:
        error = RowError(reader.line_num, None, "malformed_csv", str(exc))
        return ValidationReport(header=(), rows=(), errors=(error,))
    return validate_rows(records, schema)
