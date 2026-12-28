"""Validate CSV text against a declared column schema (variant d28c-143).

Pure standard library.  A :class:`CsvSchema` lists :class:`ColumnSpec`
entries, each naming a column, the type its values are coerced to
(``str``, ``int``, ``float`` or ``bool``), whether the column must appear in
the header, whether blank values are allowed, and optional inclusive numeric
bounds.

:func:`validate_csv` parses the text, checks the header row and then every
data row, and returns a :class:`ValidationReport` with the coerced records of
the valid rows and one :class:`RowError` per problem.  Row numbers count
non-blank CSV records: the header is row ``0`` and data rows start at ``1``;
blank lines are skipped.

Errors are reported in a deterministic order.  Header errors come first:
blank and duplicate cells in header order, missing columns in schema order,
then unexpected columns in header order; they stop row validation, because
the column mapping is unreliable.  Row errors follow by row, then by the
column's position in the schema.  A CSV syntax error ends parsing and is
reported last, at the row where it occurred.
"""

from __future__ import annotations

import csv
import io
import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

__all__ = [
    "KINDS",
    "ColumnSpec",
    "CsvSchema",
    "RowError",
    "ValidationReport",
    "coerce_value",
    "format_errors",
    "validate_csv",
    "validate_header",
]

#: Supported value types.
KINDS = ("str", "int", "float", "bool")

_INT_RE = re.compile(r"[+-]?\d+")
_TRUE = frozenset({"true", "yes", "1"})
_FALSE = frozenset({"false", "no", "0"})

Value = str | int | float | bool | None


@dataclass(frozen=True)
class ColumnSpec:
    """One expected column; bounds apply only to ``int`` and ``float``."""

    name: str
    kind: str = "str"
    required: bool = True
    nullable: bool = False
    minimum: float | None = None
    maximum: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("column name must be a non-empty string")
        if self.name != self.name.strip():
            raise ValueError(f"column name {self.name!r} has surrounding whitespace")
        if self.kind not in KINDS:
            raise ValueError(f"column {self.name!r}: unknown kind {self.kind!r}")
        for bound in (self.minimum, self.maximum):
            if bound is None:
                continue
            if self.kind not in ("int", "float"):
                raise ValueError(f"column {self.name!r}: bounds need a numeric kind")
            if isinstance(bound, bool) or not isinstance(bound, int | float):
                raise TypeError(f"column {self.name!r}: bounds must be numbers")
            if not math.isfinite(bound):
                raise ValueError(f"column {self.name!r}: bounds must be finite")
        if (
            self.minimum is not None
            and self.maximum is not None
            and self.minimum > self.maximum
        ):
            raise ValueError(f"column {self.name!r}: minimum exceeds maximum")


@dataclass(frozen=True)
class CsvSchema:
    """Ordered column specs; unknown header columns are errors unless allowed."""

    columns: tuple[ColumnSpec, ...]
    allow_extra_columns: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.columns, tuple):
            raise TypeError("columns must be a tuple of ColumnSpec")
        if not self.columns:
            raise ValueError("schema needs at least one column")
        seen: set[str] = set()
        for column in self.columns:
            if not isinstance(column, ColumnSpec):
                raise TypeError("columns must be a tuple of ColumnSpec")
            if column.name in seen:
                raise ValueError(f"duplicate column {column.name!r} in schema")
            seen.add(column.name)


@dataclass(frozen=True)
class RowError:
    """One problem; ``column`` is ``None`` for whole-row or input errors."""

    row: int
    column: str | None
    code: str
    message: str


@dataclass(frozen=True)
class ValidationReport:
    """Parsed header, coerced records of valid rows, and all errors found."""

    header: tuple[str, ...]
    records: tuple[dict[str, Value], ...]
    errors: tuple[RowError, ...]

    @property
    def ok(self) -> bool:
        return not self.errors


def coerce_value(raw: str, kind: str) -> str | int | float | bool:
    """Convert one non-blank cell to ``kind``; raise ``ValueError`` if invalid."""
    if not isinstance(raw, str):
        raise TypeError("raw value must be a string")
    if kind == "str":
        return raw
    text = raw.strip()
    if kind == "int":
        if not _INT_RE.fullmatch(text):
            raise ValueError(f"{raw!r} is not an integer")
        return int(text)
    if kind == "float":
        try:
            number = float(text)
        except ValueError:
            raise ValueError(f"{raw!r} is not a number") from None
        if not math.isfinite(number):
            raise ValueError(f"{raw!r} is not a finite number")
        return number
    if kind == "bool":
        lowered = text.lower()
        if lowered in _TRUE:
            return True
        if lowered in _FALSE:
            return False
        raise ValueError(f"{raw!r} is not a boolean")
    raise ValueError(f"unknown kind {kind!r}")


def validate_header(header: Sequence[str], schema: CsvSchema) -> list[RowError]:
    """Check a header row: blank, duplicate, missing and unexpected columns."""
    if isinstance(header, str) or not all(isinstance(cell, str) for cell in header):
        raise TypeError("header must be a sequence of strings")
    names = [cell.strip() for cell in header]
    errors: list[RowError] = []
    seen: set[str] = set()
    for position, name in enumerate(names, start=1):
        if not name:
            errors.append(
                RowError(0, None, "blank_column", f"header cell {position} is blank")
            )
        elif name in seen:
            errors.append(
                RowError(0, name, "duplicate_column", f"column {name!r} repeats")
            )
        seen.add(name)
    for column in schema.columns:
        if column.required and column.name not in seen:
            errors.append(
                RowError(
                    0,
                    column.name,
                    "missing_column",
                    f"required column {column.name!r} is absent",
                )
            )
    if not schema.allow_extra_columns:
        known = {column.name for column in schema.columns}
        for name in names:
            if name and name not in known:
                errors.append(
                    RowError(
                        0, name, "unexpected_column", f"column {name!r} is not in schema"
                    )
                )
    return errors


def _check_cell(raw: str, column: ColumnSpec, row: int) -> tuple[Value, RowError | None]:
    if not raw.strip():
        if column.nullable:
            return None, None
        return None, RowError(
            row, column.name, "missing_value", f"column {column.name!r} is blank"
        )
    try:
        value = coerce_value(raw, column.kind)
    except ValueError as exc:
        return None, RowError(row, column.name, "invalid_type", str(exc))
    if isinstance(value, int | float) and not isinstance(value, bool):
        if column.minimum is not None and value < column.minimum:
            return None, RowError(
                row,
                column.name,
                "out_of_range",
                f"{value!r} is below minimum {column.minimum!r}",
            )
        if column.maximum is not None and value > column.maximum:
            return None, RowError(
                row,
                column.name,
                "out_of_range",
                f"{value!r} is above maximum {column.maximum!r}",
            )
    return value, None


def _validate_rows(
    rows: Iterable[tuple[int, list[str]]],
    header: tuple[str, ...],
    schema: CsvSchema,
) -> tuple[list[dict[str, Value]], list[RowError]]:
    positions = {name: index for index, name in enumerate(header)}
    records: list[dict[str, Value]] = []
    errors: list[RowError] = []
    for row, cells in rows:
        if len(cells) != len(header):
            errors.append(
                RowError(
                    row,
                    None,
                    "field_count",
                    f"expected {len(header)} fields, got {len(cells)}",
                )
            )
            continue
        record: dict[str, Value] = {}
        row_errors: list[RowError] = []
        for column in schema.columns:
            if column.name not in positions:
                record[column.name] = None
                continue
            value, error = _check_cell(cells[positions[column.name]], column, row)
            if error is not None:
                row_errors.append(error)
            record[column.name] = value
        if row_errors:
            errors.extend(row_errors)
        else:
            records.append(record)
    return records, errors


def validate_csv(text: str, schema: CsvSchema) -> ValidationReport:
    """Parse ``text`` as CSV and validate its header and rows against ``schema``."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if not isinstance(schema, CsvSchema):
        raise TypeError("schema must be a CsvSchema")

    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    parsed: list[tuple[int, list[str]]] = []
    parse_error: RowError | None = None
    try:
        for cells in reader:
            if cells:
                parsed.append((len(parsed), cells))
    except csv.Error as exc:
        parse_error = RowError(len(parsed), None, "malformed_csv", str(exc))

    if not parsed:
        error = parse_error or RowError(0, None, "empty_input", "no header row")
        return ValidationReport((), (), (error,))

    header = tuple(cell.strip() for cell in parsed[0][1])
    errors = validate_header(header, schema)
    records: list[dict[str, Value]] = []
    if not errors:
        records, errors = _validate_rows(parsed[1:], header, schema)
    if parse_error is not None:
        errors.append(parse_error)
    return ValidationReport(header, tuple(records), tuple(errors))


def format_errors(report: ValidationReport) -> list[str]:
    """Render each error as one line: ``row 2, column 'age': <code>: <message>``."""
    lines = []
    for error in report.errors:
        where = f"row {error.row}"
        if error.column is not None:
            where += f", column {error.column!r}"
        lines.append(f"{where}: {error.code}: {error.message}")
    return lines
