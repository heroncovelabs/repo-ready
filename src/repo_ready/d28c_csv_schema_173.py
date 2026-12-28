"""Deterministic CSV schema validation (variant d28c-173).

A :class:`CsvSchema` describes the expected columns of a CSV document: each
:class:`ColumnSpec` names a column, the type its values are coerced to, whether
the column must appear in the header, and whether empty cells are allowed.

:func:`validate_csv` parses CSV text with the standard library, checks the
header row, coerces every cell, and returns a :class:`ValidationReport`.  Rows
are numbered by record, with the header as row 1.  Errors are always sorted by
row, then by column position in the schema, then by error code, so the same
input yields byte-identical reports.
"""

from __future__ import annotations

import csv
import io
import math
import re
from collections.abc import Sequence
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

COLUMN_TYPES = ("str", "int", "float", "bool")
HEADER_ROW = 1

_INT_RE = re.compile(r"[+-]?[0-9]+")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_TRUE_WORDS = frozenset({"true", "yes", "1"})
_FALSE_WORDS = frozenset({"false", "no", "0"})

CellValue = str | int | float | bool | None


@dataclass(frozen=True)
class ColumnSpec:
    """Expected column: header ``name``, value ``kind``, and presence rules."""

    name: str
    kind: str = "str"
    required: bool = True
    nullable: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise TypeError("column name must be a string")
        if not self.name.strip():
            raise ValueError("column name must not be blank")
        if self.kind not in COLUMN_TYPES:
            raise ValueError(
                f"unsupported column type {self.kind!r}; "
                f"expected one of {', '.join(COLUMN_TYPES)}"
            )
        if not isinstance(self.required, bool):
            raise TypeError("required must be a bool")
        if not isinstance(self.nullable, bool):
            raise TypeError("nullable must be a bool")


@dataclass(frozen=True)
class CsvSchema:
    """Ordered collection of column specs with unique names."""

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
                raise ValueError(f"duplicate column name {column.name!r}")
            seen.add(column.name)
        if not isinstance(self.allow_extra_columns, bool):
            raise TypeError("allow_extra_columns must be a bool")

    def position(self, name: str) -> int:
        """Return the schema index of ``name``; unknown names sort last."""
        for index, column in enumerate(self.columns):
            if column.name == name:
                return index
        return len(self.columns)


@dataclass(frozen=True)
class RowError:
    """One validation problem; ``column`` is ``None`` for row-level errors."""

    row: int
    column: str | None
    code: str
    message: str

    def describe(self) -> str:
        where = f"row {self.row}"
        if self.column is not None:
            where += f", column {self.column!r}"
        return f"{where}: {self.code}: {self.message}"


@dataclass(frozen=True)
class ValidationReport:
    """Outcome of :func:`validate_csv`.

    ``rows`` holds the coerced values of every data row that validated
    cleanly, keyed by column name in schema order.  ``rows_checked`` counts all
    non-blank data rows that were inspected.
    """

    header: tuple[str, ...]
    rows: tuple[dict[str, CellValue], ...] = ()
    errors: tuple[RowError, ...] = ()
    rows_checked: int = 0

    @property
    def ok(self) -> bool:
        return not self.errors


def coerce_value(raw: str, kind: str) -> CellValue:
    """Coerce a non-empty cell to ``kind``; raise ``ValueError`` on failure."""
    if not isinstance(raw, str):
        raise TypeError("raw value must be a string")
    if kind not in COLUMN_TYPES:
        raise ValueError(f"unsupported column type {kind!r}")
    if kind == "str":
        return raw
    text = raw.strip()
    if kind == "int":
        if not _INT_RE.fullmatch(text):
            raise ValueError(f"expected an integer, got {raw!r}")
        return int(text)
    if kind == "float":
        if not _FLOAT_RE.fullmatch(text):
            raise ValueError(f"expected a finite number, got {raw!r}")
        value = float(text)
        if not math.isfinite(value):
            raise ValueError(f"expected a finite number, got {raw!r}")
        return value
    lowered = text.lower()
    if lowered in _TRUE_WORDS:
        return True
    if lowered in _FALSE_WORDS:
        return False
    raise ValueError(f"expected a boolean, got {raw!r}")


def validate_header(header: Sequence[str], schema: CsvSchema) -> tuple[RowError, ...]:
    """Check a header row against ``schema`` and return sorted errors."""
    if not isinstance(schema, CsvSchema):
        raise TypeError("schema must be a CsvSchema")
    if isinstance(header, str) or not all(isinstance(name, str) for name in header):
        raise TypeError("header must be a sequence of strings")

    errors: list[RowError] = []
    known = {column.name for column in schema.columns}
    seen: set[str] = set()
    for index, name in enumerate(header, start=1):
        if not name.strip():
            errors.append(
                RowError(HEADER_ROW, None, "blank_column", f"header field {index} is blank")
            )
            continue
        if name in seen:
            errors.append(
                RowError(HEADER_ROW, name, "duplicate_column", "column appears more than once")
            )
            continue
        seen.add(name)
        if name not in known and not schema.allow_extra_columns:
            errors.append(
                RowError(HEADER_ROW, name, "unexpected_column", "column is not in the schema")
            )
    for column in schema.columns:
        if column.required and column.name not in seen:
            errors.append(
                RowError(HEADER_ROW, column.name, "missing_column", "required column is absent")
            )
    return _sorted_errors(errors, schema)


def validate_csv(text: str, schema: CsvSchema, *, delimiter: str = ",") -> ValidationReport:
    """Parse ``text`` as CSV and validate it against ``schema``.

    Header errors stop validation before any data row is inspected, since
    rows cannot be mapped to columns reliably.  Completely blank lines are
    skipped but still count towards row numbers.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if not isinstance(schema, CsvSchema):
        raise TypeError("schema must be a CsvSchema")
    if not isinstance(delimiter, str) or len(delimiter) != 1 or delimiter in "\"\r\n":
        raise ValueError("delimiter must be a single character other than a quote or newline")

    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, strict=True)
    try:
        header = next(reader, None)
    except csv.Error as exc:
        return ValidationReport(
            header=(),
            errors=(RowError(HEADER_ROW, None, "malformed_record", str(exc)),),
        )
    if not header:
        return ValidationReport(
            header=(),
            errors=(RowError(HEADER_ROW, None, "empty_input", "no header row found"),),
        )

    header_errors = validate_header(header, schema)
    if header_errors:
        return ValidationReport(header=tuple(header), errors=header_errors)

    positions = {name: index for index, name in enumerate(header)}
    rows: list[dict[str, CellValue]] = []
    errors: list[RowError] = []
    rows_checked = 0
    row_number = HEADER_ROW
    while True:
        row_number += 1
        try:
            record = next(reader)
        except StopIteration:
            break
        except csv.Error as exc:
            errors.append(RowError(row_number, None, "malformed_record", str(exc)))
            break
        if not record:
            continue
        rows_checked += 1
        if len(record) != len(header):
            errors.append(
                RowError(
                    row_number,
                    None,
                    "field_count",
                    f"expected {len(header)} fields, got {len(record)}",
                )
            )
            continue
        values, row_errors = _coerce_row(record, positions, schema, row_number)
        if row_errors:
            errors.extend(row_errors)
        else:
            rows.append(values)

    return ValidationReport(
        header=tuple(header),
        rows=tuple(rows),
        errors=_sorted_errors(errors, schema),
        rows_checked=rows_checked,
    )


def format_report(report: ValidationReport) -> str:
    """Render ``report`` as stable, newline-terminated plain text."""
    if not isinstance(report, ValidationReport):
        raise TypeError("report must be a ValidationReport")
    status = "ok" if report.ok else "invalid"
    lines = [
        f"status: {status}",
        f"rows checked: {report.rows_checked}",
        f"valid rows: {len(report.rows)}",
        f"errors: {len(report.errors)}",
    ]
    lines.extend(error.describe() for error in report.errors)
    return "\n".join(lines) + "\n"


def _coerce_row(
    record: list[str],
    positions: dict[str, int],
    schema: CsvSchema,
    row_number: int,
) -> tuple[dict[str, CellValue], list[RowError]]:
    values: dict[str, CellValue] = {}
    errors: list[RowError] = []
    for column in schema.columns:
        index = positions.get(column.name)
        raw = "" if index is None else record[index]
        if not raw.strip():
            if index is not None and not column.nullable:
                errors.append(
                    RowError(row_number, column.name, "empty_value", "value must not be empty")
                )
            values[column.name] = None
            continue
        try:
            values[column.name] = coerce_value(raw, column.kind)
        except ValueError as exc:
            errors.append(RowError(row_number, column.name, f"invalid_{column.kind}", str(exc)))
    return values, errors


def _sorted_errors(errors: list[RowError], schema: CsvSchema) -> tuple[RowError, ...]:
    def key(error: RowError) -> tuple[int, int, str, str, str]:
        position = -1 if error.column is None else schema.position(error.column)
        return (error.row, position, error.column or "", error.code, error.message)

    return tuple(sorted(errors, key=key))
