"""Validate CSV header rows, required columns, type coercions and row errors.

Variant ``d28c-073`` of the CSV schema utility.  A :class:`CsvSchema` lists the
columns a CSV document must provide, each with a :class:`ColumnSpec` naming
its type (``"str"``, ``"int"``, ``"float"`` or ``"bool"``) and whether it is
required.  :func:`validate_csv_text` parses a document and returns a
:class:`ValidationReport` holding the coerced rows that passed and a
deterministically ordered tuple of :class:`RowError` records for the rest.

Rules:

* Cells are stripped of surrounding whitespace.  An empty cell is "missing":
  it is an error for a required column and ``None`` for an optional one.
* Header names are matched exactly (after stripping).  Columns that are not
  in the schema are ignored.  Duplicate or blank header names are errors.
* ``int`` accepts an optional sign followed by ASCII digits.  ``float`` accepts
  a finite decimal number; ``inf`` and ``nan`` are rejected.  ``bool`` accepts
  ``true``/``false``/``yes``/``no``/``1``/``0`` case-insensitively.
* Fully blank lines (empty or whitespace-only) are skipped; a line of only
  delimiters such as ``,,`` is a record with empty cells and is validated.  A row with more fields than the header is an
  error, and so is a row with fewer fields when a missing cell is needed.
* Errors are sorted by ``(line, column position in schema, message)``.

Wrong argument types raise ``TypeError``; wrong argument values raise
:class:`CsvSchemaError`, a subclass of ``ValueError``.  Only the standard
library is used.
"""

from __future__ import annotations

import csv
import io
import math
import re
from dataclasses import dataclass, field
from typing import Any, Sequence

__all__ = [
    "BOOL",
    "COLUMN_TYPES",
    "CsvSchema",
    "CsvSchemaError",
    "ColumnSpec",
    "FLOAT",
    "INT",
    "RowError",
    "STR",
    "ValidationReport",
    "coerce_value",
    "parse_header",
    "missing_required_columns",
    "validate_csv_text",
]

STR = "str"
INT = "int"
FLOAT = "float"
BOOL = "bool"
COLUMN_TYPES: frozenset[str] = frozenset({STR, INT, FLOAT, BOOL})

_INT_RE = re.compile(r"[+-]?[0-9]+")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_TRUE_TOKENS = frozenset({"true", "yes", "1"})
_FALSE_TOKENS = frozenset({"false", "no", "0"})


class CsvSchemaError(ValueError):
    """Raised when a schema, column spec or other argument has a wrong value."""


@dataclass(frozen=True)
class ColumnSpec:
    """One column of a schema: its exact name, value type and requiredness."""

    name: str
    type: str = STR
    required: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise TypeError("column name must be a str")
        if not self.name or self.name != self.name.strip():
            raise CsvSchemaError("column name must be non-empty without surrounding whitespace")
        if not isinstance(self.type, str):
            raise TypeError("column type must be a str")
        if self.type not in COLUMN_TYPES:
            raise CsvSchemaError(f"unknown column type: {self.type!r}")
        if not isinstance(self.required, bool):
            raise TypeError("required must be a bool")


@dataclass(frozen=True)
class CsvSchema:
    """An ordered, non-empty collection of uniquely named columns."""

    columns: tuple[ColumnSpec, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.columns, (list, tuple)):
            raise TypeError("columns must be a list or tuple of ColumnSpec")
        columns = tuple(self.columns)
        if not columns:
            raise CsvSchemaError("schema must declare at least one column")
        seen: set[str] = set()
        for spec in columns:
            if not isinstance(spec, ColumnSpec):
                raise TypeError("every schema column must be a ColumnSpec")
            if spec.name in seen:
                raise CsvSchemaError(f"duplicate schema column: {spec.name!r}")
            seen.add(spec.name)
        object.__setattr__(self, "columns", columns)

    @property
    def names(self) -> tuple[str, ...]:
        """Column names in schema order."""
        return tuple(spec.name for spec in self.columns)


@dataclass(frozen=True, order=True)
class RowError:
    """A single validation problem.  ``line`` is 1-based; ``column`` may be None."""

    line: int
    column: str | None
    message: str


@dataclass(frozen=True)
class ValidationReport:
    """Result of validating a CSV document against a schema."""

    rows: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    errors: tuple[RowError, ...] = field(default_factory=tuple)

    @property
    def ok(self) -> bool:
        """True when no errors were recorded."""
        return not self.errors


def _check_text(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{what} must be a str")
    return value


def parse_header(fields: Sequence[str]) -> tuple[str, ...]:
    """Return the stripped header names, rejecting blank or duplicate names.

    ``fields`` must be a list or tuple of strings (a bare string is rejected).
    """
    if not isinstance(fields, (list, tuple)):
        raise TypeError("header fields must be a list or tuple of str")
    names: list[str] = []
    for raw in fields:
        names.append(_check_text(raw, "header field").strip())
    for name in names:
        if not name:
            raise CsvSchemaError("header contains a blank column name")
    if len(set(names)) != len(names):
        dupes = sorted({n for n in names if names.count(n) > 1})
        raise CsvSchemaError(f"header contains duplicate columns: {dupes}")
    return tuple(names)


def missing_required_columns(header: Sequence[str], schema: CsvSchema) -> tuple[str, ...]:
    """Return required schema column names absent from ``header``, in schema order."""
    if not isinstance(schema, CsvSchema):
        raise TypeError("schema must be a CsvSchema")
    if not isinstance(header, (list, tuple)):
        raise TypeError("header must be a list or tuple of str")
    present = {_check_text(name, "header name") for name in header}
    return tuple(spec.name for spec in schema.columns if spec.required and spec.name not in present)


def coerce_value(raw: object, type_name: object) -> Any:
    """Coerce one cell string to ``type_name``.

    Raises ``TypeError`` for non-string arguments and :class:`CsvSchemaError`
    when the text cannot be converted to the requested type.
    """
    text = _check_text(raw, "value")
    if not isinstance(type_name, str):
        raise TypeError("type name must be a str")
    if type_name not in COLUMN_TYPES:
        raise CsvSchemaError(f"unknown column type: {type_name!r}")
    text = text.strip()
    if type_name == STR:
        return text
    if type_name == INT:
        if not _INT_RE.fullmatch(text):
            raise CsvSchemaError(f"not a valid integer: {text!r}")
        try:
            return int(text)
        except ValueError as exc:  # e.g. too many digits for int conversion
            raise CsvSchemaError(f"not a valid integer: {text!r}") from exc
    if type_name == FLOAT:
        if not _FLOAT_RE.fullmatch(text):
            raise CsvSchemaError(f"not a valid float: {text!r}")
        number = float(text)
        if not math.isfinite(number):
            raise CsvSchemaError(f"float out of range: {text!r}")
        return number
    lowered = text.lower()
    if lowered in _TRUE_TOKENS:
        return True
    if lowered in _FALSE_TOKENS:
        return False
    raise CsvSchemaError(f"not a valid boolean: {text!r}")


def validate_csv_text(text: str, schema: CsvSchema) -> ValidationReport:
    """Validate a CSV document against ``schema``.

    The first non-blank record is the header.  Valid rows are returned as
    dicts keyed by schema column name, in document order.  Every problem is
    returned as a :class:`RowError`, sorted deterministically.
    """
    _check_text(text, "text")
    if not isinstance(schema, CsvSchema):
        raise TypeError("schema must be a CsvSchema")

    errors: list[RowError] = []
    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    header: tuple[str, ...] | None = None
    header_index: dict[str, int] = {}
    rows: list[dict[str, Any]] = []
    try:
        for record in reader:
            line = reader.line_num
            if not record or (len(record) == 1 and not record[0].strip()):
                continue
            if header is None:
                header = _read_header(record, line, schema, errors)
                if header is None:
                    break
                header_index = {name: i for i, name in enumerate(header)}
                continue
            _read_row(record, line, schema, header_index, rows, errors)
    except csv.Error as exc:
        errors.append(RowError(reader.line_num, None, f"malformed CSV: {exc}"))
    if header is None and not errors:
        errors.append(RowError(1, None, "missing header row"))
    errors.sort()
    return ValidationReport(rows=tuple(rows), errors=tuple(errors))


def _read_header(
    record: list[str],
    line: int,
    schema: CsvSchema,
    errors: list[RowError],
) -> tuple[str, ...] | None:
    try:
        header = parse_header(record)
    except CsvSchemaError as exc:
        errors.append(RowError(line, None, str(exc)))
        return None
    for name in missing_required_columns(header, schema):
        errors.append(RowError(line, name, "required column missing from header"))
    if any(e.line == line for e in errors):
        return None
    return header


def _read_row(
    record: list[str],
    line: int,
    schema: CsvSchema,
    header_index: dict[str, int],
    rows: list[dict[str, Any]],
    errors: list[RowError],
) -> None:
    width = len(header_index)
    if len(record) > width:
        errors.append(RowError(line, None, f"row has {len(record)} fields, expected {width}"))
        return
    row: dict[str, Any] = {}
    row_ok = True
    for spec in schema.columns:
        index = header_index.get(spec.name)
        if index is None:
            # Only optional columns can reach here: a missing required column
            # stops validation in the header check.
            row[spec.name] = None
            continue
        raw = record[index] if index < len(record) else ""
        if not raw.strip():
            if spec.required:
                errors.append(RowError(line, spec.name, "required value is missing"))
                row_ok = False
            else:
                row[spec.name] = None
            continue
        try:
            row[spec.name] = coerce_value(raw, spec.type)
        except CsvSchemaError as exc:
            errors.append(RowError(line, spec.name, str(exc)))
            row_ok = False
    if row_ok:
        rows.append(row)
