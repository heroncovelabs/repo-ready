"""Validate CSV header rows, required columns, cell types and row-level errors.

Pure standard library (variant d28c-183).  A :class:`CsvSchema` lists the
:class:`ColumnSpec` entries a CSV document must provide.  Use
:func:`validate_csv_text` to parse and check a whole document, or
:func:`validate_header` and :func:`coerce_value` for the individual steps.

Rules:

- The first non-blank record is the header.  Header names are matched exactly
  (no case folding, no stripping).  Duplicate names are errors.
- A ``required`` column must appear in the header and must not be empty in
  any data row.  An optional column may be absent from the header; its value
  is then ``None`` in every row, and an empty cell is also ``None``.
- Columns not named by the schema are errors unless ``allow_extra`` is set.
- Blank physical lines are ignored.  Every other data record must have as many
  fields as the header.
- Cells are stripped of surrounding whitespace before coercion.  Supported
  types: ``str``, ``int`` (decimal, optional sign), ``float`` (finite decimal),
  ``bool`` (``true/false/yes/no/1/0``, case-insensitive) and ``date``
  (``YYYY-MM-DD``).

Output is deterministic: header problems keep a fixed order, valid rows keep
file order, and row errors are sorted by line, then by schema column order.
"""

from __future__ import annotations

import csv
import io
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date

__all__ = [
    "COLUMN_TYPES",
    "ColumnSpec",
    "CsvRow",
    "CsvSchema",
    "CsvValidationReport",
    "RowError",
    "coerce_value",
    "validate_csv_text",
    "validate_header",
]

COLUMN_TYPES: tuple[str, ...] = ("str", "int", "float", "bool", "date")

_INT_RE = re.compile(r"[+-]?[0-9]+")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_TRUE_WORDS = frozenset({"true", "yes", "1"})
_FALSE_WORDS = frozenset({"false", "no", "0"})


def _check_text(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{what} must be str, not {type(value).__name__}")
    return value


def _check_bool(value: object, what: str) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{what} must be bool, not {type(value).__name__}")
    return value


@dataclass(frozen=True)
class ColumnSpec:
    """One column of a CSV schema."""

    name: str
    type: str = "str"
    required: bool = True

    def __post_init__(self) -> None:
        _check_text(self.name, "column name")
        if not self.name or self.name != self.name.strip():
            raise ValueError("column name must be non-empty without surrounding whitespace")
        _check_text(self.type, "column type")
        if self.type not in COLUMN_TYPES:
            raise ValueError(f"unknown column type {self.type!r}; expected one of {COLUMN_TYPES}")
        _check_bool(self.required, "required")


@dataclass(frozen=True)
class CsvSchema:
    """The columns a CSV document must (or may) provide, in schema order."""

    columns: tuple[ColumnSpec, ...]
    allow_extra: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.columns, (list, tuple)):
            raise TypeError(f"columns must be a list or tuple, not {type(self.columns).__name__}")
        columns = tuple(self.columns)
        if not columns:
            raise ValueError("schema must declare at least one column")
        seen: set[str] = set()
        for column in columns:
            if not isinstance(column, ColumnSpec):
                raise TypeError(f"schema columns must be ColumnSpec, not {type(column).__name__}")
            if column.name in seen:
                raise ValueError(f"duplicate schema column {column.name!r}")
            seen.add(column.name)
        object.__setattr__(self, "columns", columns)
        _check_bool(self.allow_extra, "allow_extra")

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(column.name for column in self.columns)


@dataclass(frozen=True)
class RowError:
    """A problem with one data record.  ``column`` is None for record-level errors."""

    line: int
    column: str | None
    message: str


@dataclass(frozen=True)
class CsvRow:
    """A valid data record: ``values`` maps every schema column, in schema order."""

    line: int
    values: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class CsvValidationReport:
    """Outcome of :func:`validate_csv_text`."""

    header: tuple[str, ...]
    header_errors: tuple[str, ...]
    data_rows: int
    rows: tuple[CsvRow, ...]
    errors: tuple[RowError, ...]

    @property
    def ok(self) -> bool:
        return not self.header_errors and not self.errors


def coerce_value(raw: str, type_name: str) -> object:
    """Coerce one cell to ``type_name``; raise ValueError when it does not fit."""
    _check_text(raw, "raw value")
    _check_text(type_name, "type name")
    if type_name not in COLUMN_TYPES:
        raise ValueError(f"unknown column type {type_name!r}; expected one of {COLUMN_TYPES}")
    value = raw.strip()
    if not value:
        raise ValueError("empty value")
    if type_name == "str":
        return value
    if type_name == "int":
        if not _INT_RE.fullmatch(value):
            raise ValueError(f"invalid int {value!r}")
        try:
            return int(value)
        except ValueError:
            raise ValueError(f"invalid int {value!r}") from None
    if type_name == "float":
        if not _FLOAT_RE.fullmatch(value):
            raise ValueError(f"invalid float {value!r}")
        try:
            number = float(value)
        except (ValueError, OverflowError):
            raise ValueError(f"invalid float {value!r}") from None
        if not math.isfinite(number):
            raise ValueError(f"float {value!r} is not finite")
        return number
    if type_name == "bool":
        lowered = value.lower()
        if lowered in _TRUE_WORDS:
            return True
        if lowered in _FALSE_WORDS:
            return False
        raise ValueError(f"invalid bool {value!r}")
    # type_name == "date"
    if not _DATE_RE.fullmatch(value):
        raise ValueError(f"invalid date {value!r}; expected YYYY-MM-DD")
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise ValueError(f"invalid date {value!r}") from None


def _check_header_names(header: object) -> tuple[str, ...]:
    if isinstance(header, (str, bytes)) or not isinstance(header, (list, tuple)):
        raise TypeError(f"header must be a list or tuple of str, not {type(header).__name__}")
    for name in header:
        if not isinstance(name, str):
            raise TypeError(f"header names must be str, not {type(name).__name__}")
    return tuple(header)


def _check_schema(schema: object) -> CsvSchema:
    if not isinstance(schema, CsvSchema):
        raise TypeError(f"schema must be CsvSchema, not {type(schema).__name__}")
    return schema


def validate_header(header: Sequence[str], schema: CsvSchema) -> tuple[str, ...]:
    """Return header problems in a fixed order: duplicates, missing required, unknown."""
    names = _check_header_names(header)
    checked = _check_schema(schema)
    problems: list[str] = []
    counts: dict[str, int] = {}
    for name in names:
        counts[name] = counts.get(name, 0) + 1
    for name in names:
        if counts[name] > 1 and f"duplicate column {name!r}" not in problems:
            problems.append(f"duplicate column {name!r}")
    present = set(names)
    for column in checked.columns:
        if column.required and column.name not in present:
            problems.append(f"missing required column {column.name!r}")
    if not checked.allow_extra:
        known = set(checked.names)
        for name in names:
            if name not in known and f"unknown column {name!r}" not in problems:
                problems.append(f"unknown column {name!r}")
    return tuple(problems)


def validate_csv_text(text: str, schema: CsvSchema) -> CsvValidationReport:
    """Parse ``text`` as CSV and validate its header and every data record."""
    _check_text(text, "text")
    checked = _check_schema(schema)

    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    header: tuple[str, ...] | None = None
    header_errors: list[str] = []
    rows: list[CsvRow] = []
    errors: list[RowError] = []
    data_rows = 0
    index: dict[str, int] = {}

    while True:
        start = reader.line_num + 1
        try:
            record = next(reader)
        except StopIteration:
            break
        except csv.Error as exc:
            if header is None:
                header_errors.append(f"malformed header: {exc}")
                header = ()
            else:
                errors.append(RowError(start, None, f"malformed CSV record: {exc}"))
            break
        if not record:
            continue  # blank physical line
        if header is None:
            header = tuple(record)
            header_errors.extend(validate_header(header, checked))
            if header_errors:
                break
            index = {name: position for position, name in enumerate(header)}
            continue

        data_rows += 1
        if len(record) != len(header):
            errors.append(
                RowError(start, None, f"expected {len(header)} fields, found {len(record)}")
            )
            continue
        values: dict[str, object] = {}
        row_errors: list[RowError] = []
        for column in checked.columns:
            if column.name not in index:
                values[column.name] = None
                continue
            raw = record[index[column.name]].strip()
            if not raw:
                if column.required:
                    row_errors.append(RowError(start, column.name, "missing required value"))
                values[column.name] = None
                continue
            try:
                values[column.name] = coerce_value(raw, column.type)
            except ValueError as exc:
                row_errors.append(RowError(start, column.name, str(exc)))
        if row_errors:
            errors.extend(row_errors)
        else:
            rows.append(CsvRow(start, values))

    if header is None:
        header_errors.append("missing header row")
    return CsvValidationReport(
        header=header if header is not None else (),
        header_errors=tuple(header_errors),
        data_rows=data_rows,
        rows=tuple(rows),
        errors=tuple(errors),
    )
