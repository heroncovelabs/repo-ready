"""Validate CSV text against a declared column schema (variant d28c-203).

Pure standard library.  A :class:`CsvSchema` lists :class:`ColumnSpec`
entries, each with a column ``name``, a ``kind`` (``str``, ``int``,
``float`` or ``bool``) and a ``required`` flag.  :func:`validate_csv` parses
the text, checks the header row and then coerces every data row:

- the header must exist, have no blank or duplicate names, contain every
  required column and, unless ``allow_extra`` is set, nothing else;
- every data row must have exactly as many fields as the header;
- required columns must hold a non-blank value; blank optional values
  coerce to ``None``;
- typed values are stripped and must parse strictly (``int`` accepts only
  ASCII digits with an optional sign, ``float`` rejects ``nan``/``inf``,
  ``bool`` accepts ``true/false/yes/no/1/0`` in any case).

Row data is not checked when the header is invalid.  Errors are reported
as :class:`RowError` values carrying the source line on which the record
starts (the header is line 1), ordered by line and then by header column
order, so reports are deterministic.  Blank lines are skipped.
"""

from __future__ import annotations

import csv
import io
import math
import re
from dataclasses import dataclass

__all__ = [
    "KINDS",
    "ColumnSpec",
    "CsvSchema",
    "RowError",
    "ValidationReport",
    "format_errors",
    "validate_csv",
]

#: Supported column kinds.
KINDS = ("str", "int", "float", "bool")

_INT_RE = re.compile(r"[+-]?[0-9]+")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_BOM = chr(0xFEFF)
_TRUE = frozenset({"true", "yes", "1"})
_FALSE = frozenset({"false", "no", "0"})

Value = str | int | float | bool | None


@dataclass(frozen=True)
class ColumnSpec:
    """One expected column: its header ``name``, value ``kind`` and presence."""

    name: str
    kind: str = "str"
    required: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("column name must be a non-empty string")
        if self.name != self.name.strip():
            raise ValueError(f"column name {self.name!r} has surrounding whitespace")
        if self.kind not in KINDS:
            raise ValueError(f"column {self.name!r}: unknown kind {self.kind!r}")
        if not isinstance(self.required, bool):
            raise TypeError(f"column {self.name!r}: required must be a bool")


@dataclass(frozen=True)
class CsvSchema:
    """An ordered set of uniquely named columns."""

    columns: tuple[ColumnSpec, ...]
    allow_extra: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.columns, tuple) or not self.columns:
            raise ValueError("schema needs a non-empty tuple of columns")
        seen: set[str] = set()
        for column in self.columns:
            if not isinstance(column, ColumnSpec):
                raise TypeError(f"schema columns must be ColumnSpec, got {column!r}")
            if column.name in seen:
                raise ValueError(f"duplicate column {column.name!r} in schema")
            seen.add(column.name)
        if not isinstance(self.allow_extra, bool):
            raise TypeError("allow_extra must be a bool")


@dataclass(frozen=True)
class RowError:
    """A problem found on ``line``; ``column`` is ``None`` for whole-row issues."""

    line: int
    column: str | None
    code: str
    message: str


@dataclass(frozen=True)
class ValidationReport:
    """The parsed header, the coerced rows and every error found, in order."""

    header: tuple[str, ...]
    rows: tuple[dict[str, Value], ...]
    errors: tuple[RowError, ...]

    @property
    def ok(self) -> bool:
        return not self.errors


def validate_csv(text: str, schema: CsvSchema, *, delimiter: str = ",") -> ValidationReport:
    """Validate ``text`` against ``schema``; see the module docstring."""
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    if not isinstance(schema, CsvSchema):
        raise TypeError(f"schema must be a CsvSchema, got {type(schema).__name__}")
    if not isinstance(delimiter, str) or len(delimiter) != 1 or delimiter in "\"\r\n":
        raise ValueError(f"delimiter must be a single non-quote character, got {delimiter!r}")

    records, parse_error = _read_records(text.removeprefix(_BOM), delimiter)
    if not records:
        errors = [parse_error] if parse_error else [RowError(1, None, "empty_input", "no header row")]
        return ValidationReport((), (), tuple(errors))

    header_line, raw_header = records[0]
    header = tuple(cell.strip() for cell in raw_header)
    errors = _check_header(header, schema, header_line)
    rows: list[dict[str, Value]] = []
    if not errors:
        specs = {column.name: column for column in schema.columns}
        for line, fields in records[1:]:
            row = _check_row(line, fields, header, specs, errors)
            if row is not None:
                rows.append(row)
    if parse_error:
        errors.append(parse_error)
    return ValidationReport(header, tuple(rows), tuple(errors))


def format_errors(report: ValidationReport) -> str:
    """Render one ``line N[, column 'x']: code: message`` line per error."""
    lines = []
    for error in report.errors:
        where = f"line {error.line}"
        if error.column is not None:
            where += f", column {error.column!r}"
        lines.append(f"{where}: {error.code}: {error.message}")
    return "\n".join(lines)


def _read_records(text: str, delimiter: str) -> tuple[list[tuple[int, list[str]]], RowError | None]:
    """Return non-blank records with their start lines, plus any parse error."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, strict=True)
    records: list[tuple[int, list[str]]] = []
    start = 1
    while True:
        try:
            fields = next(reader)
        except StopIteration:
            return records, None
        except csv.Error as exc:
            return records, RowError(start, None, "malformed_record", str(exc))
        if fields:
            records.append((start, fields))
        start = reader.line_num + 1


def _check_header(header: tuple[str, ...], schema: CsvSchema, line: int) -> list[RowError]:
    errors: list[RowError] = []
    seen: set[str] = set()
    for position, name in enumerate(header, start=1):
        if not name:
            errors.append(RowError(line, None, "blank_column", f"header cell {position} is blank"))
        elif name in seen:
            errors.append(RowError(line, name, "duplicate_column", "column appears more than once"))
        seen.add(name)
    for column in schema.columns:
        if column.required and column.name not in seen:
            errors.append(RowError(line, column.name, "missing_column", "required column is absent"))
    if not schema.allow_extra:
        known = {column.name for column in schema.columns}
        for name in header:
            if name and name not in known:
                errors.append(RowError(line, name, "unexpected_column", "column is not in the schema"))
    return errors


def _check_row(
    line: int,
    fields: list[str],
    header: tuple[str, ...],
    specs: dict[str, ColumnSpec],
    errors: list[RowError],
) -> dict[str, Value] | None:
    """Coerce one record, appending its errors; return ``None`` if it failed."""
    if len(fields) != len(header):
        message = f"expected {len(header)} fields, got {len(fields)}"
        errors.append(RowError(line, None, "field_count", message))
        return None
    row: dict[str, Value] = {}
    failed = False
    for name, raw in zip(header, fields):
        spec = specs.get(name)
        if spec is None:
            continue
        try:
            row[name] = _coerce(raw, spec)
        except ValueError as exc:
            code, message = exc.args
            errors.append(RowError(line, name, code, message))
            failed = True
    for column in specs.values():
        row.setdefault(column.name, None)
    return None if failed else row


def _coerce(raw: str, spec: ColumnSpec) -> Value:
    text = raw.strip()
    if not text:
        if spec.required:
            raise ValueError("missing_value", "required value is blank")
        return None
    if spec.kind == "str":
        return raw
    if spec.kind == "int" and _INT_RE.fullmatch(text):
        return int(text)
    if spec.kind == "float" and _FLOAT_RE.fullmatch(text):
        value = float(text)
        if math.isfinite(value):
            return value
    if spec.kind == "bool":
        lowered = text.lower()
        if lowered in _TRUE:
            return True
        if lowered in _FALSE:
            return False
    raise ValueError("invalid_type", f"{text!r} is not a valid {spec.kind}")
