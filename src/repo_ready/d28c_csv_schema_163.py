"""Deterministic CSV schema validation (variant d28c-163).

``validate_csv`` checks CSV text against a :class:`CsvSchema`:

- the header row must exist, have no blank or duplicate column names,
  contain every required column and (unless ``allow_extra_columns`` is set)
  no column the schema does not declare;
- every data record must have exactly as many fields as the header;
- every cell is coerced to its column type (``str``, ``int``, ``float`` or
  ``bool``); required columns must not be empty, empty optional cells become
  ``None``.

Header problems are fatal: data records are not inspected when the header is
invalid.  Blank lines are skipped.  Errors are reported as :class:`RowError`
values in input order (by line, then by header column position), so the same
input always yields the same report.  Only the standard library is used.
"""

from __future__ import annotations

import csv
import io
import math
import re
from dataclasses import dataclass
from typing import Union

__all__ = [
    "COLUMN_TYPES",
    "ColumnSpec",
    "CsvSchema",
    "RowError",
    "ValidationReport",
    "coerce_value",
    "validate_csv",
    "validate_header",
]

Value = Union[str, int, float, bool, None]

COLUMN_TYPES = ("str", "int", "float", "bool")

_BOM = chr(0xFEFF)
_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")
_TRUE = frozenset({"true", "yes", "1"})
_FALSE = frozenset({"false", "no", "0"})


@dataclass(frozen=True)
class ColumnSpec:
    """One declared column: its header name, value type and requiredness."""

    name: str
    type: str = "str"
    required: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("column name must be a non-empty string")
        if self.type not in COLUMN_TYPES:
            raise ValueError(
                f"column {self.name!r}: unknown type {self.type!r}; "
                f"expected one of {', '.join(COLUMN_TYPES)}"
            )
        if not isinstance(self.required, bool):
            raise TypeError(f"column {self.name!r}: required must be a bool")


@dataclass(frozen=True)
class CsvSchema:
    """An ordered set of column specs plus the extra-column policy."""

    columns: tuple[ColumnSpec, ...]
    allow_extra_columns: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.columns, (tuple, list)):
            raise TypeError("columns must be a tuple or list of ColumnSpec")
        columns = tuple(self.columns)
        if not columns:
            raise ValueError("schema must declare at least one column")
        seen: set[str] = set()
        for column in columns:
            if not isinstance(column, ColumnSpec):
                raise TypeError("columns must contain only ColumnSpec values")
            if column.name in seen:
                raise ValueError(f"duplicate column in schema: {column.name!r}")
            seen.add(column.name)
        if not isinstance(self.allow_extra_columns, bool):
            raise TypeError("allow_extra_columns must be a bool")
        object.__setattr__(self, "columns", columns)

    def column(self, name: str) -> ColumnSpec | None:
        """Return the spec named ``name``, or ``None`` if undeclared."""
        for column in self.columns:
            if column.name == name:
                return column
        return None


@dataclass(frozen=True, order=True)
class RowError:
    """A single problem found at a physical CSV ``line`` (1-based).

    ``column`` is ``None`` for record-level problems such as a wrong field
    count.  ``code`` is a stable machine-readable identifier.
    """

    line: int
    column: str | None
    code: str
    message: str

    def format(self) -> str:
        """Render as ``line N[, column 'x']: code: message``."""
        where = f"line {self.line}"
        if self.column is not None:
            where += f", column {self.column!r}"
        return f"{where}: {self.code}: {self.message}"


@dataclass(frozen=True)
class ValidationReport:
    """Outcome of :func:`validate_csv`.

    ``rows`` holds the coerced values of every valid data record, keyed by
    schema column name in schema order; ``errors`` lists every problem.
    """

    header: tuple[str, ...]
    rows: tuple[dict[str, Value], ...] = ()
    errors: tuple[RowError, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.errors

    def format_errors(self) -> list[str]:
        return [error.format() for error in self.errors]


def coerce_value(raw: str, type_name: str) -> Value:
    """Convert a raw cell to ``type_name``; raise ``ValueError`` if invalid.

    Surrounding whitespace is ignored for ``int``, ``float`` and ``bool``;
    ``str`` values are returned unchanged.  Non-finite floats are rejected.
    """
    if not isinstance(raw, str):
        raise TypeError("raw value must be a string")
    if type_name == "str":
        return raw
    text = raw.strip()
    if type_name == "int":
        if not _INT_RE.match(text):
            raise ValueError(f"not an integer: {raw!r}")
        return int(text)
    if type_name == "float":
        if not _FLOAT_RE.match(text):
            raise ValueError(f"not a number: {raw!r}")
        value = float(text)
        if not math.isfinite(value):
            raise ValueError(f"number out of range: {raw!r}")
        return value
    if type_name == "bool":
        lowered = text.lower()
        if lowered in _TRUE:
            return True
        if lowered in _FALSE:
            return False
        raise ValueError(f"not a boolean: {raw!r}")
    raise ValueError(f"unknown type {type_name!r}")


def validate_header(
    header: list[str] | tuple[str, ...], schema: CsvSchema, line: int = 1
) -> list[RowError]:
    """Return header problems in column order, then missing required columns."""
    if not isinstance(schema, CsvSchema):
        raise TypeError("schema must be a CsvSchema")
    if not isinstance(header, (list, tuple)) or not all(
        isinstance(name, str) for name in header
    ):
        raise TypeError("header must be a sequence of strings")
    errors: list[RowError] = []
    seen: set[str] = set()
    for position, name in enumerate(header, start=1):
        if not name.strip():
            errors.append(
                RowError(line, None, "blank_column", f"column {position} has no name")
            )
        elif name in seen:
            errors.append(
                RowError(line, name, "duplicate_column", "column appears more than once")
            )
        elif schema.column(name) is None and not schema.allow_extra_columns:
            errors.append(
                RowError(line, name, "unknown_column", "column is not in the schema")
            )
        seen.add(name)
    for column in schema.columns:
        if column.required and column.name not in seen:
            errors.append(
                RowError(line, column.name, "missing_column", "required column is absent")
            )
    return errors


def validate_csv(text: str, schema: CsvSchema) -> ValidationReport:
    """Validate CSV ``text`` against ``schema`` and coerce its values."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if not isinstance(schema, CsvSchema):
        raise TypeError("schema must be a CsvSchema")
    if text.startswith(_BOM):
        text = text[len(_BOM):]

    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    records: list[tuple[int, list[str]]] = []
    parse_error: RowError | None = None
    try:
        for record in reader:
            if record:
                records.append((reader.line_num, record))
    except csv.Error as exc:
        parse_error = RowError(reader.line_num, None, "malformed_record", str(exc))

    if not records:
        error = parse_error or RowError(1, None, "missing_header", "no header row")
        return ValidationReport(header=(), errors=(error,))

    header_line, header_fields = records[0]
    header = tuple(header_fields)
    errors = validate_header(header, schema, header_line)
    if errors:
        return ValidationReport(header=header, errors=tuple(errors))

    positions = {name: index for index, name in enumerate(header)}
    rows: list[dict[str, Value]] = []
    for line, record in records[1:]:
        row_errors, row = _check_record(line, record, header, positions, schema)
        errors.extend(row_errors)
        if not row_errors:
            rows.append(row)
    if parse_error is not None:
        errors.append(parse_error)
    return ValidationReport(header=header, rows=tuple(rows), errors=tuple(errors))


def _check_record(
    line: int,
    record: list[str],
    header: tuple[str, ...],
    positions: dict[str, int],
    schema: CsvSchema,
) -> tuple[list[RowError], dict[str, Value]]:
    if len(record) != len(header):
        error = RowError(
            line,
            None,
            "field_count",
            f"expected {len(header)} fields, found {len(record)}",
        )
        return [error], {}
    # Errors are keyed by header position so they follow the file's column order.
    found: list[tuple[int, RowError]] = []
    values: dict[str, Value] = {}
    for column in schema.columns:
        position = positions.get(column.name)
        if position is None:
            values[column.name] = None
            continue
        raw = record[position]
        if not raw.strip():
            if column.required:
                error = RowError(line, column.name, "missing_value", "value is required")
                found.append((position, error))
            values[column.name] = None
            continue
        try:
            values[column.name] = coerce_value(raw, column.type)
        except ValueError as exc:
            error = RowError(line, column.name, f"invalid_{column.type}", str(exc))
            found.append((position, error))
    found.sort(key=lambda item: item[0])
    return [error for _, error in found], values
