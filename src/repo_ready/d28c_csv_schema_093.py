"""Deterministic CSV schema validation (variant d28c-093).

A :class:`CsvSchema` describes the expected columns of a CSV document: their
names, value types (``str``, ``int``, ``float`` or ``bool``), whether they must
be present in the header, whether empty cells are allowed, and optional
inclusive numeric bounds.

:func:`validate_csv` parses CSV text and :func:`validate_rows` checks
pre-split records.  Both return a :class:`ValidationReport` holding the
coerced rows plus every problem found, as :class:`RowError` entries sorted by
row number, then header column position, then error code.  Row numbers are
1-based record indexes where the header is row 1; blank records are skipped but
still counted so numbers match the source.

Header problems (missing required columns, duplicates, blank or unexpected
names) are reported on row 1 and stop data-row validation, since column
positions cannot be trusted.  A record whose field count differs from the
header yields a single ``field_count`` error and is not coerced.

Only the standard library is used.
"""

from __future__ import annotations

import csv
import io
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

ColumnValue = str | int | float | bool | None

COLUMN_TYPES: tuple[str, ...] = ("str", "int", "float", "bool")
_NUMERIC_TYPES = frozenset({"int", "float"})

_INT_RE = re.compile(r"[+-]?\d+", re.ASCII)
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?", re.ASCII)
_TRUE_WORDS = frozenset({"true", "yes", "1"})
_FALSE_WORDS = frozenset({"false", "no", "0"})

HEADER_ROW = 1


@dataclass(frozen=True)
class ColumnSpec:
    """Expected shape of a single CSV column."""

    name: str
    type: str = "str"
    required: bool = True
    nullable: bool = False
    minimum: int | float | None = None
    maximum: int | float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("column name must be a non-empty string")
        if self.name != self.name.strip():
            raise ValueError(f"column name {self.name!r} has surrounding whitespace")
        if self.type not in COLUMN_TYPES:
            raise ValueError(
                f"column {self.name!r}: type must be one of {', '.join(COLUMN_TYPES)}"
            )
        for flag in ("required", "nullable"):
            if not isinstance(getattr(self, flag), bool):
                raise TypeError(f"column {self.name!r}: {flag} must be a bool")
        for bound in ("minimum", "maximum"):
            value = getattr(self, bound)
            if value is None:
                continue
            if self.type not in _NUMERIC_TYPES:
                raise ValueError(
                    f"column {self.name!r}: {bound} only applies to int or float columns"
                )
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"column {self.name!r}: {bound} must be a number")
            if not math.isfinite(value):
                raise ValueError(f"column {self.name!r}: {bound} must be finite")
        if (
            self.minimum is not None
            and self.maximum is not None
            and self.minimum > self.maximum
        ):
            raise ValueError(f"column {self.name!r}: minimum exceeds maximum")


@dataclass(frozen=True)
class CsvSchema:
    """An ordered collection of column specs."""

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
                raise TypeError("columns must contain only ColumnSpec instances")
            if column.name in seen:
                raise ValueError(f"duplicate column spec {column.name!r}")
            seen.add(column.name)
        if not isinstance(self.allow_extra_columns, bool):
            raise TypeError("allow_extra_columns must be a bool")

    def column(self, name: str) -> ColumnSpec | None:
        """Return the spec named ``name`` or ``None``."""
        for column in self.columns:
            if column.name == name:
                return column
        return None


@dataclass(frozen=True, order=True)
class RowError:
    """A single validation problem; ``column`` is ``None`` for whole-row errors."""

    row: int
    column_index: int
    code: str
    column: str | None = field(compare=False)
    message: str = field(compare=False)


@dataclass(frozen=True)
class ValidationReport:
    """Outcome of validating a CSV document."""

    header: tuple[str, ...]
    rows: tuple[Mapping[str, ColumnValue], ...]
    errors: tuple[RowError, ...]

    @property
    def ok(self) -> bool:
        return not self.errors

    def format_errors(self) -> list[str]:
        """Render errors as stable ``row N[, column C]: code: message`` lines."""
        lines = []
        for error in self.errors:
            where = f"row {error.row}"
            if error.column is not None:
                where += f", column {error.column}"
            lines.append(f"{where}: {error.code}: {error.message}")
        return lines


def coerce_value(raw: str, column: ColumnSpec) -> ColumnValue:
    """Convert one raw cell to the column's type, raising ``ValueError`` if invalid."""
    if not isinstance(raw, str):
        raise TypeError("raw value must be a string")
    if not isinstance(column, ColumnSpec):
        raise TypeError("column must be a ColumnSpec")
    if raw == "":
        if column.nullable:
            return None
        raise ValueError("value is required")
    if column.type == "str":
        return raw
    if column.type == "bool":
        word = raw.lower()
        if word in _TRUE_WORDS:
            return True
        if word in _FALSE_WORDS:
            return False
        raise ValueError(f"{raw!r} is not a boolean")
    value: int | float
    if column.type == "int":
        if not _INT_RE.fullmatch(raw):
            raise ValueError(f"{raw!r} is not an integer")
        value = int(raw)
    else:
        if not _FLOAT_RE.fullmatch(raw):
            raise ValueError(f"{raw!r} is not a finite number")
        value = float(raw)
        if not math.isfinite(value):
            raise ValueError(f"{raw!r} is not a finite number")
    if column.minimum is not None and value < column.minimum:
        raise ValueError(f"{value!r} is below minimum {column.minimum!r}")
    if column.maximum is not None and value > column.maximum:
        raise ValueError(f"{value!r} is above maximum {column.maximum!r}")
    return value


def validate_header(header: Sequence[str], schema: CsvSchema) -> list[RowError]:
    """Check a header row against ``schema``; errors are sorted and on row 1."""
    _check_record(header, "header")
    _check_schema(schema)
    errors: list[RowError] = []
    if not header:
        return [RowError(HEADER_ROW, -1, "empty_header", None, "header row is empty")]
    seen: set[str] = set()
    for index, name in enumerate(header):
        if not name.strip():
            errors.append(
                RowError(HEADER_ROW, index, "blank_column", None, f"column {index + 1} has no name")
            )
        elif name in seen:
            errors.append(
                RowError(HEADER_ROW, index, "duplicate_column", name, "column name repeated")
            )
        elif not schema.allow_extra_columns and schema.column(name) is None:
            errors.append(
                RowError(HEADER_ROW, index, "unexpected_column", name, "column not in schema")
            )
        seen.add(name)
    missing_index = len(header)
    for column in schema.columns:
        if column.required and column.name not in seen:
            errors.append(
                RowError(
                    HEADER_ROW,
                    missing_index,
                    "missing_column",
                    column.name,
                    "required column absent from header",
                )
            )
            missing_index += 1
    return sorted(errors)


def validate_rows(records: Iterable[Sequence[str]], schema: CsvSchema) -> ValidationReport:
    """Validate pre-split records whose first non-blank entry is the header."""
    _check_schema(schema)
    return _validate(records, schema)


def validate_csv(text: str, schema: CsvSchema, *, delimiter: str = ",") -> ValidationReport:
    """Parse ``text`` as CSV and validate it against ``schema``."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if not isinstance(delimiter, str) or len(delimiter) != 1 or delimiter in "\r\n\"":
        raise ValueError("delimiter must be a single non-quote, non-newline character")
    _check_schema(schema)
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, strict=True)
    return _validate(reader, schema)


def _validate(records: Iterable[Sequence[str]], schema: CsvSchema) -> ValidationReport:
    header: tuple[str, ...] | None = None
    specs: list[ColumnSpec | None] = []
    rows: list[dict[str, ColumnValue]] = []
    errors: list[RowError] = []
    iterator = iter(records)
    row = 0
    while True:
        row += 1
        try:
            record = next(iterator)
        except StopIteration:
            break
        except csv.Error as exc:
            # The parser cannot resynchronise after bad quoting; stop here.
            errors.append(RowError(row, -1, "malformed", None, str(exc)))
            break
        _check_record(record, f"record {row}")
        if not record:
            continue
        if header is None:
            header = tuple(record)
            header_errors = validate_header(header, schema)
            if header_errors:
                return ValidationReport(header, (), tuple(header_errors))
            specs = [schema.column(name) for name in header]
            continue
        if len(record) != len(header):
            errors.append(
                RowError(
                    row,
                    -1,
                    "field_count",
                    None,
                    f"expected {len(header)} fields, got {len(record)}",
                )
            )
            continue
        values: dict[str, ColumnValue] = {}
        row_ok = True
        for index, (raw, spec) in enumerate(zip(record, specs)):
            if spec is None:
                continue
            try:
                values[spec.name] = coerce_value(raw, spec)
            except ValueError as exc:
                code = "empty_value" if raw == "" else "invalid_value"
                errors.append(RowError(row, index, code, spec.name, str(exc)))
                row_ok = False
        if row_ok:
            rows.append({column.name: values.get(column.name) for column in schema.columns})
    if header is None:
        errors.append(RowError(HEADER_ROW, -1, "empty_header", None, "input has no header row"))
    return ValidationReport(header or (), tuple(rows), tuple(sorted(errors)))


def _check_schema(schema: object) -> None:
    if not isinstance(schema, CsvSchema):
        raise TypeError("schema must be a CsvSchema")


def _check_record(record: object, label: str) -> None:
    if isinstance(record, (str, bytes)) or not isinstance(record, Sequence):
        raise TypeError(f"{label} must be a sequence of strings")
    if not all(isinstance(cell, str) for cell in record):
        raise TypeError(f"{label} must contain only strings")
