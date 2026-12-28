"""Validate CSV header rows, required columns, type coercions and row errors.

Pure standard library (variant d28c-043).  The public API is:

- :class:`ColumnSpec` and :class:`Schema`: the expected columns.  A column
  has a ``type`` of ``"str"``, ``"int"``, ``"float"``, ``"bool"`` or ``"date"``.
  A ``required`` column must appear in the header.  An empty cell is allowed
  only when the column is ``nullable``; it is then coerced to ``None``.
- :func:`validate_header`: checks a header row against a schema and raises
  :class:`CsvSchemaError` for a malformed or mismatched header.
- :func:`validate_rows`: coerces data rows and collects :class:`RowError`
  entries instead of raising, so one bad record does not hide the others.
- :func:`validate_csv_text`: parses CSV text with :mod:`csv` and runs both
  steps.

Output is deterministic.  Valid rows keep their input order.  Errors are sorted
by ``(line, column position, message)``.  Lines are 1-based.  For
:func:`validate_rows` the caller sets the first data line, which defaults to 2.

Invalid arguments raise :class:`CsvSchemaError`, which subclasses
:class:`ValueError`.  Wrong argument types raise :class:`TypeError`.
"""

from __future__ import annotations

import csv
import datetime as _dt
import io
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Union

__all__ = [
    "ALLOWED_TYPES",
    "ColumnSpec",
    "CsvSchemaError",
    "CsvValidationReport",
    "RowError",
    "Schema",
    "coerce_value",
    "validate_csv_text",
    "validate_header",
    "validate_rows",
]

ALLOWED_TYPES = frozenset({"str", "int", "float", "bool", "date"})

Coerced = Union[str, int, float, bool, _dt.date, None]

_INT_RE = re.compile(r"[+-]?[0-9]+")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_BOOL_TRUE = frozenset({"true", "yes", "1", "y", "t"})
_BOOL_FALSE = frozenset({"false", "no", "0", "n", "f"})


class CsvSchemaError(ValueError):
    """Raised for a malformed schema, header, or argument value."""


@dataclass(frozen=True)
class ColumnSpec:
    """One expected column: its ``name``, ``type`` and flags."""

    name: str
    type: str = "str"
    required: bool = True
    nullable: bool = False

    def __post_init__(self) -> None:
        _check_str(self.name, "ColumnSpec.name")
        if not self.name.strip():
            raise CsvSchemaError("ColumnSpec.name must not be blank")
        _check_str(self.type, "ColumnSpec.type")
        if self.type not in ALLOWED_TYPES:
            raise CsvSchemaError(
                f"ColumnSpec.type must be one of {sorted(ALLOWED_TYPES)}, got {self.type!r}"
            )
        _check_bool(self.required, "ColumnSpec.required")
        _check_bool(self.nullable, "ColumnSpec.nullable")


@dataclass(frozen=True)
class Schema:
    """An ordered set of columns.  Header names are matched case-sensitively.

    With ``allow_extra`` false, header columns absent from ``columns`` are a
    schema error.  Otherwise they are ignored by :func:`validate_rows`.
    """

    columns: tuple[ColumnSpec, ...]
    allow_extra: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.columns, tuple):
            raise CsvSchemaError("Schema.columns must be a tuple of ColumnSpec")
        if not self.columns:
            raise CsvSchemaError("Schema.columns must not be empty")
        for col in self.columns:
            if not isinstance(col, ColumnSpec):
                raise CsvSchemaError("Schema.columns must contain only ColumnSpec")
        names = [c.name for c in self.columns]
        dupes = sorted({n for n in names if names.count(n) > 1})
        if dupes:
            raise CsvSchemaError(f"duplicate schema column(s): {dupes}")
        _check_bool(self.allow_extra, "Schema.allow_extra")


@dataclass(frozen=True)
class RowError:
    """One deterministic problem.  ``line`` is 1-based; ``column`` may be None."""

    line: int
    column: str | None
    message: str


@dataclass(frozen=True)
class CsvValidationReport:
    """Result of :func:`validate_rows`.

    ``rows`` holds one ``dict`` per valid record, keyed by schema column name
    and in input order.  ``errors`` holds the sorted :class:`RowError` values.
    """

    rows: tuple[dict[str, Coerced], ...]
    errors: tuple[RowError, ...]

    @property
    def ok(self) -> bool:
        """Return ``True`` when no row error was recorded."""
        return not self.errors


def _check_str(value: Any, label: str) -> None:
    if type(value) is not str:
        raise TypeError(f"{label} must be a str, got {type(value).__name__}")


def _check_bool(value: Any, label: str) -> None:
    if type(value) is not bool:
        raise TypeError(f"{label} must be a bool, got {type(value).__name__}")


def _check_fields(row: Any, label: str) -> tuple[str, ...]:
    if not isinstance(row, (list, tuple)):
        raise TypeError(f"{label} must be a list or tuple of str, got {type(row).__name__}")
    for field in row:
        if type(field) is not str:
            raise TypeError(f"{label} must contain only str, got {type(field).__name__}")
    return tuple(row)


def _check_schema(schema: Any) -> Schema:
    if not isinstance(schema, Schema):
        raise TypeError(f"schema must be a Schema, got {type(schema).__name__}")
    return schema


def validate_header(header: Sequence[str], schema: Schema) -> tuple[str, ...]:
    """Check a header row against ``schema`` and return it as a tuple.

    Raises :class:`CsvSchemaError` for a blank or duplicate header name, a
    missing required column, or (unless ``allow_extra``) an unknown column.
    """
    fields = _check_fields(header, "header")
    _check_schema(schema)
    if not fields:
        raise CsvSchemaError("header must not be empty")
    for name in fields:
        if not name.strip():
            raise CsvSchemaError("header contains a blank column name")
    dupes = sorted({n for n in fields if fields.count(n) > 1})
    if dupes:
        raise CsvSchemaError(f"duplicate header column(s): {dupes}")
    present = set(fields)
    known = {c.name for c in schema.columns}
    missing = sorted(c.name for c in schema.columns if c.required and c.name not in present)
    if missing:
        raise CsvSchemaError(f"missing required column(s): {missing}")
    if not schema.allow_extra:
        unknown = sorted(n for n in present if n not in known)
        if unknown:
            raise CsvSchemaError(f"unknown column(s) not in schema: {unknown}")
    return fields


def coerce_value(raw: str, spec: ColumnSpec) -> Coerced:
    """Coerce one raw cell to ``spec.type``.

    Surrounding whitespace is stripped first.  An empty cell becomes ``None``
    when the column is nullable and raises ``ValueError`` otherwise.  Other
    failures raise ``ValueError`` with a short message.
    """
    _check_str(raw, "raw")
    if not isinstance(spec, ColumnSpec):
        raise TypeError(f"spec must be a ColumnSpec, got {type(spec).__name__}")
    text = raw.strip()
    if text == "":
        if spec.nullable:
            return None
        raise ValueError("empty value")
    if spec.type == "str":
        return text
    if spec.type == "int":
        if not _INT_RE.fullmatch(text):
            raise ValueError(f"not an integer: {text!r}")
        return int(text)
    if spec.type == "float":
        if not _FLOAT_RE.fullmatch(text):
            raise ValueError(f"not a number: {text!r}")
        value = float(text)
        if not math.isfinite(value):
            raise ValueError(f"number out of range: {text!r}")
        return value
    if spec.type == "bool":
        lowered = text.lower()
        if lowered in _BOOL_TRUE:
            return True
        if lowered in _BOOL_FALSE:
            return False
        raise ValueError(f"not a boolean: {text!r}")
    # spec.type == "date"
    if not _DATE_RE.fullmatch(text):
        raise ValueError(f"not an ISO date (YYYY-MM-DD): {text!r}")
    try:
        return _dt.date.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(f"not a valid date: {text!r}") from exc


def _validate_records(
    fields: tuple[str, ...],
    records: Sequence[tuple[int, tuple[str, ...]]],
    schema: Schema,
) -> CsvValidationReport:
    index = {name: i for i, name in enumerate(fields)}
    specs = sorted((c for c in schema.columns if c.name in index), key=lambda c: index[c.name])

    valid: list[dict[str, Coerced]] = []
    errors: list[tuple[int, int, str, str]] = []
    for line, cells in records:
        if len(cells) != len(fields):
            errors.append(
                (line, -1, "", f"expected {len(fields)} field(s), got {len(cells)}")
            )
            continue
        record: dict[str, Coerced] = {}
        row_ok = True
        for spec in specs:
            pos = index[spec.name]
            try:
                record[spec.name] = coerce_value(cells[pos], spec)
            except ValueError as exc:
                row_ok = False
                errors.append((line, pos, spec.name, str(exc)))
        if row_ok:
            valid.append(record)

    errors.sort()
    return CsvValidationReport(
        rows=tuple(valid),
        errors=tuple(RowError(line, column or None, msg) for line, _, column, msg in errors),
    )


def validate_rows(
    header: Sequence[str],
    rows: Iterable[Sequence[str]],
    schema: Schema,
    *,
    first_line: int = 2,
) -> CsvValidationReport:
    """Coerce ``rows`` (data only, no header) against ``schema``.

    ``header`` is checked first with :func:`validate_header`.  Each row must
    have exactly one field per header column.  Each cell is then coerced with
    :func:`coerce_value`.  A row with any error is dropped from ``rows`` and
    all of its errors are recorded.  Row ``n`` of ``rows`` is reported at line
    ``first_line + n``, so ``first_line`` is the line of the first data row
    and must be an int of at least 1.
    """
    fields = validate_header(header, schema)
    if type(first_line) is not int:
        raise TypeError(f"first_line must be an int, got {type(first_line).__name__}")
    if first_line < 1:
        raise CsvSchemaError("first_line must be at least 1")
    if isinstance(rows, (str, bytes, Mapping)) or not isinstance(rows, Iterable):
        raise TypeError("rows must be an iterable of lists or tuples of str")
    records = [
        (first_line + offset, _check_fields(row, f"row at line {first_line + offset}"))
        for offset, row in enumerate(rows)
    ]
    return _validate_records(fields, records, schema)


def validate_csv_text(text: str, schema: Schema) -> CsvValidationReport:
    """Parse CSV ``text`` with :mod:`csv` and validate it against ``schema``.

    The first record is the header.  Physical blank lines are skipped.  Each
    other record is reported at the line on which it ends, which is its
    physical line unless a quoted cell spans several lines.  Text with a
    header and no records is accepted and yields an empty report.
    """
    if type(text) is not str:
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    _check_schema(schema)
    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    records: list[tuple[int, tuple[str, ...]]] = []
    try:
        for rec in reader:
            if rec:
                records.append((reader.line_num, tuple(rec)))
    except csv.Error as exc:
        raise CsvSchemaError(f"malformed CSV: {exc}") from exc
    if not records:
        raise CsvSchemaError("CSV text has no header row")
    _, header = records[0]
    fields = validate_header(header, schema)
    return _validate_records(fields, records[1:], schema)
