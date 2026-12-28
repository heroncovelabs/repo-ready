"""Validate CSV text against a declared column schema (variant d28c-123).

Pure standard library.  A :class:`CsvSchema` lists :class:`ColumnSpec`
entries, each with a ``name``, a ``type`` from :data:`COLUMN_TYPES` and two
flags:

- ``required``: the column must appear in the header row;
- ``nullable``: an empty cell is accepted and coerced to ``None``.

:func:`validate_csv` checks the header row first.  Header problems (blank or
duplicate names, missing required columns, unexpected columns when
``allow_extra_columns`` is false) are reported on line 1 and stop validation,
because the rows cannot be mapped reliably.  Otherwise every data row is
checked for its field count and each cell is coerced to its column type.

Errors are :class:`RowError` values sorted by line, then by the column's
position in the header (row-wide errors first), then by code, so reports are
deterministic.  Rows without errors are returned as coerced records.
"""

from __future__ import annotations

import csv
import io
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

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

#: Supported column types.
COLUMN_TYPES = ("str", "int", "float", "bool")

Value = str | int | float | bool | None

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?")
_TRUE = frozenset({"true", "yes", "1"})
_FALSE = frozenset({"false", "no", "0"})


@dataclass(frozen=True)
class ColumnSpec:
    """One expected column of the CSV."""

    name: str
    type: str = "str"
    required: bool = True
    nullable: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError(f"column name must be a non-empty string, got {self.name!r}")
        if self.type not in COLUMN_TYPES:
            raise ValueError(
                f"column {self.name!r} has unknown type {self.type!r}; "
                f"expected one of {', '.join(COLUMN_TYPES)}"
            )
        for flag in ("required", "nullable"):
            if not isinstance(getattr(self, flag), bool):
                raise TypeError(f"column {self.name!r}: {flag} must be a bool")


@dataclass(frozen=True)
class CsvSchema:
    """An ordered set of uniquely named columns."""

    columns: tuple[ColumnSpec, ...]
    allow_extra_columns: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.columns, tuple) or not self.columns:
            raise ValueError("schema columns must be a non-empty tuple of ColumnSpec")
        seen: set[str] = set()
        for column in self.columns:
            if not isinstance(column, ColumnSpec):
                raise TypeError(f"schema columns must be ColumnSpec, got {column!r}")
            if column.name in seen:
                raise ValueError(f"duplicate column in schema: {column.name!r}")
            seen.add(column.name)
        if not isinstance(self.allow_extra_columns, bool):
            raise TypeError("allow_extra_columns must be a bool")


@dataclass(frozen=True)
class RowError:
    """One problem found on a physical CSV line (1-based, header is line 1).

    ``column`` is ``None`` for problems affecting the whole row or input.
    """

    line: int
    column: str | None
    code: str
    message: str


@dataclass(frozen=True)
class ValidationReport:
    """Outcome of :func:`validate_csv`."""

    header: tuple[str, ...]
    records: tuple[dict[str, Value], ...]
    errors: tuple[RowError, ...]

    @property
    def ok(self) -> bool:
        return not self.errors


def coerce_value(raw: str, column_type: str) -> Value:
    """Convert one cell to ``column_type``; raise ``ValueError`` if it does not fit.

    ``str`` values are returned unchanged; other types ignore surrounding
    whitespace.  Floats must be finite decimal literals, and bools accept
    ``true/false``, ``yes/no`` and ``1/0`` in any case.
    """
    if not isinstance(raw, str):
        raise TypeError(f"raw value must be a string, got {raw!r}")
    if column_type not in COLUMN_TYPES:
        raise ValueError(f"unknown column type {column_type!r}")
    if column_type == "str":
        return raw
    text = raw.strip()
    if column_type == "int":
        if not _INT_RE.fullmatch(text):
            raise ValueError(f"expected an integer, got {raw!r}")
        return int(text)
    if column_type == "float":
        if not _FLOAT_RE.fullmatch(text):
            raise ValueError(f"expected a number, got {raw!r}")
        number = float(text)
        if not math.isfinite(number):
            raise ValueError(f"number out of range: {raw!r}")
        return number
    lowered = text.lower()
    if lowered in _TRUE:
        return True
    if lowered in _FALSE:
        return False
    raise ValueError(f"expected a boolean, got {raw!r}")


def validate_header(header: Sequence[str], schema: CsvSchema) -> list[RowError]:
    """Return the problems with ``header`` as line-1 errors in header order."""
    if not isinstance(schema, CsvSchema):
        raise TypeError("schema must be a CsvSchema")
    errors: list[RowError] = []
    known = {column.name for column in schema.columns}
    seen: set[str] = set()
    for position, name in enumerate(header, start=1):
        if not isinstance(name, str):
            raise TypeError(f"header field {position} must be a string, got {name!r}")
        if not name.strip():
            errors.append(
                RowError(1, None, "blank_header", f"header field {position} is blank")
            )
        elif name in seen:
            errors.append(RowError(1, name, "duplicate_column", f"duplicate column {name!r}"))
        elif name not in known and not schema.allow_extra_columns:
            errors.append(
                RowError(1, name, "unexpected_column", f"unexpected column {name!r}")
            )
        seen.add(name)
    for column in schema.columns:
        if column.required and column.name not in seen:
            errors.append(
                RowError(
                    1,
                    column.name,
                    "missing_column",
                    f"required column {column.name!r} is missing",
                )
            )
    return errors


def validate_csv(text: str, schema: CsvSchema) -> ValidationReport:
    """Validate CSV ``text`` against ``schema``.

    Blank lines are skipped.  Empty input yields a single ``empty_input``
    error on line 0; a syntax error (such as an unterminated quote) is
    reported as ``malformed_csv`` and ends validation.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}")
    if not isinstance(schema, CsvSchema):
        raise TypeError("schema must be a CsvSchema")

    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    header: tuple[str, ...] = ()
    records: list[dict[str, Value]] = []
    errors: list[RowError] = []
    try:
        for fields in reader:
            if not fields:
                continue
            if not header:
                header = tuple(fields)
                errors.extend(validate_header(header, schema))
                if errors:
                    break
                continue
            row_errors, record = _validate_row(reader.line_num, fields, header, schema)
            errors.extend(row_errors)
            if not row_errors:
                records.append(record)
    except csv.Error as exc:
        errors.append(RowError(reader.line_num, None, "malformed_csv", str(exc)))

    if not header and not errors:
        errors.append(RowError(0, None, "empty_input", "input has no header row"))
    return ValidationReport(header, tuple(records), tuple(sorted(errors, key=_error_key(header))))


def _validate_row(
    line: int, fields: list[str], header: tuple[str, ...], schema: CsvSchema
) -> tuple[list[RowError], dict[str, Value]]:
    if len(fields) != len(header):
        message = f"expected {len(header)} fields, got {len(fields)}"
        return [RowError(line, None, "field_count", message)], {}
    cells = dict(zip(header, fields))
    errors: list[RowError] = []
    record: dict[str, Value] = dict(cells)
    for column in schema.columns:
        if column.name not in cells:
            record[column.name] = None
            continue
        raw = cells[column.name]
        blank = raw == "" or (column.type != "str" and not raw.strip())
        if blank:
            if column.nullable:
                record[column.name] = None
            else:
                errors.append(
                    RowError(line, column.name, "empty_value", f"{column.name!r} is empty")
                )
            continue
        try:
            record[column.name] = coerce_value(raw, column.type)
        except ValueError as exc:
            errors.append(RowError(line, column.name, "invalid_" + column.type, str(exc)))
    return errors, record


def _error_key(header: tuple[str, ...]) -> Callable[[RowError], tuple[int, int, str, str]]:
    positions: dict[str, int] = {}
    for index, name in enumerate(header):
        positions.setdefault(name, index)

    def key(error: RowError) -> tuple[int, int, str, str]:
        if error.column is None:
            position = -1
        else:
            position = positions.get(error.column, len(header))
        return (error.line, position, error.code, error.message)

    return key
