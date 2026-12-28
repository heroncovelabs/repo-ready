"""Validate CSV text against a declared column schema (variant d28c-233).

A :class:`Schema` is an ordered tuple of :class:`ColumnSpec` entries.  Each
spec names a column, its value type (``str``, ``int``, ``float`` or
``bool``), whether the column must appear in the header, whether an empty
cell is allowed, and optional inclusive numeric bounds.

``validate_csv`` checks the header row first.  Header problems (missing,
duplicate, blank or unexpected column names) are reported as
:attr:`ValidationReport.header_errors` and stop row processing, because cells
cannot be attributed to columns reliably.  Otherwise every data record is
coerced cell by cell; failures become :class:`RowError` entries ordered by
record number and then by header position, so identical input always yields
an identical report.  Records are numbered like spreadsheet rows: the header
is row 1 and the first data record is row 2.  Blank lines are skipped but
still counted.  Only the standard library is used.
"""

from __future__ import annotations

import csv
import io
import math
import re
from dataclasses import dataclass, field

__all__ = [
    "BOOL_FALSE",
    "BOOL_TRUE",
    "COLUMN_TYPES",
    "ColumnSpec",
    "RowError",
    "Schema",
    "ValidationReport",
    "Value",
    "coerce_value",
    "validate_csv",
    "validate_header",
]

Value = str | int | float | bool | None

COLUMN_TYPES = ("str", "int", "float", "bool")
BOOL_TRUE = frozenset({"true", "yes", "1"})
BOOL_FALSE = frozenset({"false", "no", "0"})

_INT_RE = re.compile(r"[+-]?[0-9]+")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_BOM = chr(0xFEFF)


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


@dataclass(frozen=True)
class ColumnSpec:
    """Declaration of one expected column."""

    name: str
    type: str = "str"
    required: bool = True
    nullable: bool = False
    min_value: int | float | None = None
    max_value: int | float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("column name must be a non-empty string")
        if self.name != self.name.strip():
            raise ValueError(f"column name {self.name!r} has surrounding whitespace")
        if self.type not in COLUMN_TYPES:
            raise ValueError(f"column {self.name!r}: unknown type {self.type!r}")
        if not isinstance(self.required, bool) or not isinstance(self.nullable, bool):
            raise TypeError(f"column {self.name!r}: required and nullable must be bool")
        for bound in (self.min_value, self.max_value):
            if bound is None:
                continue
            if self.type not in ("int", "float"):
                raise ValueError(f"column {self.name!r}: bounds require a numeric type")
            if not _is_number(bound) or not math.isfinite(bound):
                raise TypeError(f"column {self.name!r}: bounds must be finite numbers")
        if (
            self.min_value is not None
            and self.max_value is not None
            and self.min_value > self.max_value
        ):
            raise ValueError(f"column {self.name!r}: min_value exceeds max_value")


@dataclass(frozen=True)
class Schema:
    """Ordered set of column specs; ``allow_extra`` permits undeclared columns."""

    columns: tuple[ColumnSpec, ...]
    allow_extra: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.columns, tuple) or not self.columns:
            raise ValueError("schema columns must be a non-empty tuple")
        seen: set[str] = set()
        for spec in self.columns:
            if not isinstance(spec, ColumnSpec):
                raise TypeError("schema columns must be ColumnSpec instances")
            if spec.name in seen:
                raise ValueError(f"duplicate column {spec.name!r} in schema")
            seen.add(spec.name)
        if not isinstance(self.allow_extra, bool):
            raise TypeError("allow_extra must be bool")

    def column(self, name: str) -> ColumnSpec | None:
        """Return the spec named ``name``, or ``None`` when undeclared."""
        for spec in self.columns:
            if spec.name == name:
                return spec
        return None


@dataclass(frozen=True, order=True)
class RowError:
    """One problem in a data record; ``column`` is ``None`` for whole-record errors."""

    row: int
    position: int
    column: str | None = field(compare=False)
    message: str = field(compare=False)

    def __str__(self) -> str:
        where = f"row {self.row}" if self.column is None else f"row {self.row}, column {self.column!r}"
        return f"{where}: {self.message}"


@dataclass(frozen=True)
class ValidationReport:
    """Outcome of :func:`validate_csv`."""

    header: tuple[str, ...]
    header_errors: tuple[str, ...]
    rows: tuple[dict[str, Value], ...]
    errors: tuple[RowError, ...]

    @property
    def ok(self) -> bool:
        return not self.header_errors and not self.errors


def validate_header(header: tuple[str, ...] | list[str], schema: Schema) -> tuple[str, ...]:
    """Return header problems in a fixed order; an empty tuple means valid.

    Order: blank names, duplicates (header order), missing required columns
    (schema order), then unexpected columns (header order).
    """
    if not isinstance(schema, Schema):
        raise TypeError("schema must be a Schema")
    if not isinstance(header, (tuple, list)) or not all(isinstance(n, str) for n in header):
        raise TypeError("header must be a sequence of strings")
    problems: list[str] = []
    for index, name in enumerate(header, start=1):
        if not name.strip():
            problems.append(f"column {index} has a blank name")
    seen: set[str] = set()
    for name in header:
        if name in seen and name.strip():
            problems.append(f"duplicate column {name!r}")
        seen.add(name)
    for spec in schema.columns:
        if spec.required and spec.name not in seen:
            problems.append(f"missing required column {spec.name!r}")
    if not schema.allow_extra:
        for name in header:
            if name.strip() and schema.column(name) is None:
                problems.append(f"unexpected column {name!r}")
    return tuple(dict.fromkeys(problems))


def coerce_value(raw: str, spec: ColumnSpec) -> Value:
    """Convert the cell text ``raw`` according to ``spec``.

    Numeric and boolean cells ignore surrounding whitespace; ``str`` cells are
    returned verbatim.  An empty (or whitespace-only) cell yields ``None`` for
    nullable columns.  Raises ``ValueError`` describing the failure otherwise.
    """
    if not isinstance(raw, str):
        raise TypeError("raw value must be a string")
    if not isinstance(spec, ColumnSpec):
        raise TypeError("spec must be a ColumnSpec")
    text = raw.strip()
    if not text:
        if spec.nullable:
            return None
        raise ValueError("value is required")
    if spec.type == "str":
        return raw
    if spec.type == "bool":
        lowered = text.lower()
        if lowered in BOOL_TRUE:
            return True
        if lowered in BOOL_FALSE:
            return False
        raise ValueError(f"invalid bool {raw!r}")
    value: int | float
    if spec.type == "int":
        if not _INT_RE.fullmatch(text):
            raise ValueError(f"invalid int {raw!r}")
        value = int(text)
    else:
        if not _FLOAT_RE.fullmatch(text):
            raise ValueError(f"invalid float {raw!r}")
        value = float(text)
        if not math.isfinite(value):
            raise ValueError(f"float {raw!r} is out of range")
    if spec.min_value is not None and value < spec.min_value:
        raise ValueError(f"{value} is below minimum {spec.min_value}")
    if spec.max_value is not None and value > spec.max_value:
        raise ValueError(f"{value} is above maximum {spec.max_value}")
    return value


def validate_csv(text: str, schema: Schema, *, delimiter: str = ",") -> ValidationReport:
    """Validate the CSV document ``text`` against ``schema``.

    Valid records are returned as dicts keyed by schema column name (in schema
    order); optional columns absent from the header map to ``None`` and
    undeclared extra columns are dropped.  Records with any error are omitted
    from :attr:`ValidationReport.rows`.  A syntactically broken document (for
    example an unterminated quote) ends processing with a whole-record error.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if not isinstance(schema, Schema):
        raise TypeError("schema must be a Schema")
    if not isinstance(delimiter, str) or len(delimiter) != 1 or delimiter in "\"\r\n":
        raise ValueError("delimiter must be a single character other than a quote or newline")

    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, strict=True)
    try:
        header_row = next(reader, None)
    except csv.Error as exc:
        return ValidationReport((), (f"malformed header row: {exc}",), (), ())
    if header_row is None or not header_row:
        return ValidationReport((), ("missing header row",), (), ())
    if header_row[0].startswith(_BOM):
        header_row[0] = header_row[0][len(_BOM):]
    header = tuple(header_row)
    header_errors = validate_header(header, schema)
    if header_errors:
        return ValidationReport(header, header_errors, (), ())

    specs = [schema.column(name) for name in header]
    rows: list[dict[str, Value]] = []
    errors: list[RowError] = []
    row_number = 1
    while True:
        try:
            record = next(reader)
        except StopIteration:
            break
        except csv.Error as exc:
            errors.append(RowError(row_number + 1, 0, None, f"malformed record: {exc}"))
            break
        row_number += 1
        if not record:
            continue
        if len(record) != len(header):
            errors.append(
                RowError(row_number, 0, None, f"expected {len(header)} fields, got {len(record)}")
            )
            continue
        values: dict[str, Value] = {}
        row_errors: list[RowError] = []
        for position, (spec, raw) in enumerate(zip(specs, record), start=1):
            if spec is None:
                continue
            try:
                values[spec.name] = coerce_value(raw, spec)
            except ValueError as exc:
                row_errors.append(RowError(row_number, position, spec.name, str(exc)))
        if row_errors:
            errors.extend(row_errors)
        else:
            rows.append({spec.name: values.get(spec.name) for spec in schema.columns})
    return ValidationReport(header, (), tuple(rows), tuple(sorted(errors)))
