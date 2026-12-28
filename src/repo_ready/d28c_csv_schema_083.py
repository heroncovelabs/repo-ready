"""Stdlib-only CSV schema validation (variant d28c-083).

``validate_csv`` parses CSV text against a :class:`CsvSchema` and returns a
:class:`ValidationReport` holding the coerced records and every problem found:

- the header row is checked for blank, duplicate, missing required and
  (unless ``allow_extra`` is set) unexpected column names; when the header is
  invalid no data rows are validated;
- each data row is checked for its field count, empty required values, type
  coercion failures and numeric bounds;
- malformed CSV (for example an unterminated quote) stops parsing and is
  reported at the record where it occurred.

Row numbers are 1-based CSV record numbers with the header as row 1; blank
records are skipped but still counted.  Errors are ordered by row, then by
column position, so reports are deterministic for a given input.
"""

from __future__ import annotations

import csv
import io
import math
import re
from dataclasses import dataclass, field

COLUMN_TYPES = frozenset({"str", "int", "float", "bool"})

_INT_RE = re.compile(r"[+-]?\d+", re.ASCII)
_FLOAT_RE = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", re.ASCII)
_TRUE = frozenset({"true", "yes", "1"})
_FALSE = frozenset({"false", "no", "0"})

Value = str | int | float | bool | None


@dataclass(frozen=True)
class ColumnSpec:
    """One expected column.

    ``minimum`` and ``maximum`` are inclusive bounds and only apply to ``int``
    and ``float`` columns.  An optional column may be absent from the header or
    left empty, in which case its value is ``None``.
    """

    name: str
    type: str = "str"
    required: bool = True
    minimum: int | float | None = None
    maximum: int | float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("column name must be a non-empty string")
        if self.name != self.name.strip():
            raise ValueError(f"column name {self.name!r} has surrounding whitespace")
        if self.type not in COLUMN_TYPES:
            raise ValueError(f"column {self.name!r} has unknown type {self.type!r}")
        if not isinstance(self.required, bool):
            raise TypeError(f"column {self.name!r}: required must be a bool")
        for bound in (self.minimum, self.maximum):
            if bound is None:
                continue
            if self.type not in ("int", "float"):
                raise ValueError(f"column {self.name!r}: bounds require a numeric type")
            if isinstance(bound, bool) or not isinstance(bound, (int, float)) or not math.isfinite(bound):
                raise TypeError(f"column {self.name!r}: bounds must be finite numbers")
        if self.minimum is not None and self.maximum is not None and self.minimum > self.maximum:
            raise ValueError(f"column {self.name!r}: minimum exceeds maximum")


@dataclass(frozen=True)
class CsvSchema:
    """An ordered set of uniquely named columns."""

    columns: tuple[ColumnSpec, ...]
    allow_extra: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.columns, (str, bytes)):
            raise TypeError("columns must be a sequence of ColumnSpec")
        columns = tuple(self.columns)
        if not columns:
            raise ValueError("schema must declare at least one column")
        if not all(isinstance(column, ColumnSpec) for column in columns):
            raise TypeError("columns must be a sequence of ColumnSpec")
        names = [column.name for column in columns]
        if len(set(names)) != len(names):
            raise ValueError("schema column names must be unique")
        if not isinstance(self.allow_extra, bool):
            raise TypeError("allow_extra must be a bool")
        object.__setattr__(self, "columns", columns)


@dataclass(frozen=True, order=True)
class RowError:
    """A single problem; ``column`` is empty for row-level problems."""

    row: int
    column: str
    code: str
    message: str


@dataclass(frozen=True)
class ValidationReport:
    """Result of :func:`validate_csv`.

    ``records`` holds one dict per valid data row, keyed by schema column name
    in schema order; rows with any error are left out.
    """

    header: tuple[str, ...]
    records: tuple[dict[str, Value], ...] = field(default=())
    errors: tuple[RowError, ...] = field(default=())

    @property
    def ok(self) -> bool:
        """Return ``True`` when no errors were found."""
        return not self.errors


class _RangeError(ValueError):
    """Coercion succeeded but the number is out of bounds."""


def coerce_value(raw: str, column: ColumnSpec) -> Value:
    """Coerce one raw field for ``column``.

    Non-string types ignore surrounding whitespace.  Empty values become
    ``None`` for optional columns.  Raises ``ValueError`` when the value is
    missing, cannot be coerced or falls outside the column bounds.
    """
    if not isinstance(raw, str):
        raise TypeError("raw value must be a string")
    if not isinstance(column, ColumnSpec):
        raise TypeError("column must be a ColumnSpec")
    text = raw.strip()
    if not text:
        if column.required:
            raise ValueError("value is required")
        return None
    if column.type == "str":
        return raw
    if column.type == "bool":
        lowered = text.lower()
        if lowered in _TRUE:
            return True
        if lowered in _FALSE:
            return False
        raise ValueError(f"expected bool, got {raw!r}")
    number: int | float
    if column.type == "int":
        if not _INT_RE.fullmatch(text):
            raise ValueError(f"expected int, got {raw!r}")
        number = int(text)
    else:
        if not _FLOAT_RE.fullmatch(text):
            raise ValueError(f"expected float, got {raw!r}")
        number = float(text)
        if not math.isfinite(number):
            raise ValueError(f"expected finite float, got {raw!r}")
    if column.minimum is not None and number < column.minimum:
        raise _RangeError(f"{number} is below minimum {column.minimum}")
    if column.maximum is not None and number > column.maximum:
        raise _RangeError(f"{number} is above maximum {column.maximum}")
    return number


def validate_header(header: list[str] | tuple[str, ...], schema: CsvSchema) -> tuple[RowError, ...]:
    """Return the header-row errors for ``header`` (row 1), in column order."""
    if not isinstance(schema, CsvSchema):
        raise TypeError("schema must be a CsvSchema")
    if isinstance(header, (str, bytes)) or not all(isinstance(name, str) for name in header):
        raise TypeError("header must be a sequence of strings")
    names = [name.strip() for name in header]
    known = {column.name for column in schema.columns}
    errors: list[RowError] = []
    seen: set[str] = set()
    for position, name in enumerate(names, start=1):
        if not name:
            errors.append(RowError(1, "", "blank_column", f"header field {position} is blank"))
        elif name in seen:
            errors.append(RowError(1, name, "duplicate_column", f"column {name!r} appears more than once"))
        elif name not in known and not schema.allow_extra:
            errors.append(RowError(1, name, "unexpected_column", f"column {name!r} is not in the schema"))
        seen.add(name)
    for column in schema.columns:
        if column.required and column.name not in seen:
            errors.append(RowError(1, column.name, "missing_column", f"required column {column.name!r} is missing"))
    return tuple(errors)


def validate_csv(text: str, schema: CsvSchema) -> ValidationReport:
    """Validate CSV ``text`` against ``schema``; see the module docstring."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if not isinstance(schema, CsvSchema):
        raise TypeError("schema must be a CsvSchema")
    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    row_number = 1
    try:
        header_fields = next(reader, None)
    except csv.Error as exc:
        return ValidationReport((), errors=(RowError(1, "", "malformed", str(exc)),))
    if header_fields is None or not any(name.strip() for name in header_fields):
        return ValidationReport((), errors=(RowError(1, "", "missing_header", "input has no header row"),))
    header = tuple(name.strip() for name in header_fields)
    header_errors = validate_header(header, schema)
    if header_errors:
        return ValidationReport(header, errors=header_errors)

    positions = {name: index for index, name in enumerate(header)}
    records: list[dict[str, Value]] = []
    errors: list[RowError] = []
    while True:
        row_number += 1
        try:
            fields = next(reader)
        except StopIteration:
            break
        except csv.Error as exc:
            errors.append(RowError(row_number, "", "malformed", str(exc)))
            break
        if not fields:
            continue
        if len(fields) != len(header):
            message = f"expected {len(header)} fields, got {len(fields)}"
            errors.append(RowError(row_number, "", "field_count", message))
            continue
        row_errors, record = _validate_fields(row_number, fields, positions, schema)
        if row_errors:
            errors.extend(row_errors)
        else:
            records.append(record)
    return ValidationReport(header, tuple(records), tuple(errors))


def _validate_fields(
    row_number: int,
    fields: list[str],
    positions: dict[str, int],
    schema: CsvSchema,
) -> tuple[list[RowError], dict[str, Value]]:
    """Coerce one row's fields, collecting errors in header column order."""
    located: list[tuple[int, RowError]] = []
    record: dict[str, Value] = {}
    for column in schema.columns:
        position = positions.get(column.name)
        if position is None:
            record[column.name] = None
            continue
        try:
            record[column.name] = coerce_value(fields[position], column)
        except _RangeError as exc:
            located.append((position, RowError(row_number, column.name, "out_of_range", str(exc))))
        except ValueError as exc:
            code = "missing_value" if not fields[position].strip() else "invalid_type"
            located.append((position, RowError(row_number, column.name, code, str(exc))))
    located.sort(key=lambda item: item[0])
    return [error for _, error in located], record


def format_report(report: ValidationReport) -> str:
    """Render ``report`` as newline-terminated lines, one per error, or ``ok``."""
    if not isinstance(report, ValidationReport):
        raise TypeError("report must be a ValidationReport")
    if report.ok:
        return "ok\n"
    lines = []
    for error in report.errors:
        location = f"row {error.row}" + (f", column {error.column!r}" if error.column else "")
        lines.append(f"{location}: {error.code}: {error.message}")
    return "\n".join(lines) + "\n"
