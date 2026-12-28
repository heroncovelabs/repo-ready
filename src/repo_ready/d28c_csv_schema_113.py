"""Validate CSV header rows, required columns, type coercions and row errors.

A :class:`CsvSchema` lists :class:`ColumnSpec` entries (name, type, required).
:func:`check_header` verifies a header row against a schema, and
:func:`validate_csv` parses CSV text and returns a :class:`CsvValidationResult`
holding the coerced rows plus every problem found as a :class:`RowError`.

Supported column types are ``"str"``, ``"int"``, ``"float"`` and ``"bool"``.
Cell values are stripped before numeric and boolean coercion; ``str`` values
are kept exactly as written.  An empty cell is *missing*: it becomes ``None``
for an optional column and a :class:`RowError` for a required one.

Error handling follows one rule: invalid *arguments* raise ``TypeError``
(wrong type) or ``ValueError`` (wrong value), while invalid *data* never
raises and is reported as :class:`RowError` entries.  Errors are sorted by
line number and then by column position, so identical input always yields
identical output.  Only the standard library is used.
"""

from __future__ import annotations

import csv
import io
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

__all__ = [
    "BOOL_TRUE_VALUES",
    "BOOL_FALSE_VALUES",
    "ColumnSpec",
    "CsvSchema",
    "CsvValidationResult",
    "RowError",
    "ValidRow",
    "SUPPORTED_TYPES",
    "check_header",
    "coerce_value",
    "validate_csv",
]

SUPPORTED_TYPES: tuple[str, ...] = ("str", "int", "float", "bool")
BOOL_TRUE_VALUES: frozenset[str] = frozenset({"true", "yes", "1"})
BOOL_FALSE_VALUES: frozenset[str] = frozenset({"false", "no", "0"})

_INT_RE = re.compile(r"[+-]?[0-9]+")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")


def _check_name(value: object, what: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{what} must be a str, not {type(value).__name__}")
    if not value:
        raise ValueError(f"{what} must not be empty")
    if value != value.strip():
        raise ValueError(f"{what} must not have leading or trailing whitespace")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in value):
        raise ValueError(f"{what} must not contain control characters")


@dataclass(frozen=True)
class ColumnSpec:
    """One expected CSV column.

    ``name`` must match the header cell exactly.  ``type`` is one of
    :data:`SUPPORTED_TYPES`.  ``required`` columns must be present in the header
    and must not contain empty cells.
    """

    name: str
    type: str = "str"
    required: bool = True

    def __post_init__(self) -> None:
        _check_name(self.name, "column name")
        if not isinstance(self.type, str):
            raise TypeError(f"column type must be a str, not {type(self.type).__name__}")
        if self.type not in SUPPORTED_TYPES:
            raise ValueError(
                f"unsupported column type {self.type!r}; expected one of {SUPPORTED_TYPES}"
            )
        if not isinstance(self.required, bool):
            raise TypeError(f"required must be a bool, not {type(self.required).__name__}")


@dataclass(frozen=True)
class CsvSchema:
    """An ordered set of :class:`ColumnSpec` entries.

    With ``allow_extra_columns`` false (the default), header cells that are not
    in the schema are reported as errors.  Column names must be unique.
    """

    columns: tuple[ColumnSpec, ...]
    allow_extra_columns: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.columns, (tuple, list)):
            raise TypeError(f"columns must be a tuple, not {type(self.columns).__name__}")
        columns = tuple(self.columns)
        for spec in columns:
            if not isinstance(spec, ColumnSpec):
                raise TypeError(f"every column must be a ColumnSpec, not {type(spec).__name__}")
        if not columns:
            raise ValueError("schema must declare at least one column")
        names = [spec.name for spec in columns]
        if len(set(names)) != len(names):
            duplicates = sorted({name for name in names if names.count(name) > 1})
            raise ValueError(f"duplicate column names in schema: {duplicates}")
        if not isinstance(self.allow_extra_columns, bool):
            raise TypeError(
                f"allow_extra_columns must be a bool, not {type(self.allow_extra_columns).__name__}"
            )
        object.__setattr__(self, "columns", columns)


@dataclass(frozen=True)
class RowError:
    """A problem found at ``line`` (1-based, as reported by :mod:`csv`).

    ``column`` is the header name the problem belongs to, or ``None`` when the
    problem concerns the whole record.
    """

    line: int
    column: str | None
    message: str


@dataclass(frozen=True)
class ValidRow:
    """A fully valid record: its ``line`` and coerced ``values`` keyed by column name."""

    line: int
    values: Mapping[str, Any]


@dataclass(frozen=True)
class CsvValidationResult:
    """Outcome of :func:`validate_csv`.

    ``rows`` holds only the valid records, in file order.  ``errors`` holds every
    problem, sorted by line and then column position.  ``ok`` is true when there
    are no errors.
    """

    header: tuple[str, ...]
    rows: tuple[ValidRow, ...] = field(default=())
    errors: tuple[RowError, ...] = field(default=())

    @property
    def ok(self) -> bool:
        return not self.errors


def coerce_value(raw: object, column_type: str) -> Any:
    """Convert the cell text ``raw`` to ``column_type``.

    ``str`` returns ``raw`` unchanged.  ``int``, ``float`` and ``bool`` strip
    surrounding whitespace first; ``float`` must be finite and ``bool`` accepts
    only ``true/yes/1`` and ``false/no/0`` (case-insensitive).  Raises
    ``TypeError`` for a non-str ``raw`` or ``column_type``, and ``ValueError``
    when the text cannot be converted.
    """
    if not isinstance(raw, str):
        raise TypeError(f"raw value must be a str, not {type(raw).__name__}")
    if not isinstance(column_type, str):
        raise TypeError(f"column_type must be a str, not {type(column_type).__name__}")
    if column_type not in SUPPORTED_TYPES:
        raise ValueError(
            f"unsupported column type {column_type!r}; expected one of {SUPPORTED_TYPES}"
        )
    if column_type == "str":
        return raw
    text = raw.strip()
    if column_type == "int":
        if not _INT_RE.fullmatch(text):
            raise ValueError(f"not an integer: {raw!r}")
        try:
            return int(text)
        except ValueError as exc:  # too many digits for int conversion
            raise ValueError(f"integer out of range: {raw!r}") from exc
    if column_type == "float":
        if not _FLOAT_RE.fullmatch(text):
            raise ValueError(f"not a number: {raw!r}")
        try:
            number = float(text)
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"number out of range: {raw!r}") from exc
        if not math.isfinite(number):
            raise ValueError(f"number is not finite: {raw!r}")
        return number
    lowered = text.lower()
    if lowered in BOOL_TRUE_VALUES:
        return True
    if lowered in BOOL_FALSE_VALUES:
        return False
    raise ValueError(f"not a boolean: {raw!r}")


def _check_header_cells(header: Sequence[str]) -> None:
    if not isinstance(header, Sequence) or isinstance(header, (str, bytes)):
        raise TypeError(f"header must be a sequence of str, not {type(header).__name__}")
    for cell in header:
        if not isinstance(cell, str):
            raise TypeError(f"header cells must be str, not {type(cell).__name__}")


def _header_errors(header: Sequence[str], schema: CsvSchema, line: int) -> list[RowError]:
    errors: list[RowError] = []
    if not header:
        return [RowError(line, None, "header row is empty")]
    seen: set[str] = set()
    for cell in header:
        if cell in seen:
            errors.append(RowError(line, cell, "duplicate header column"))
        seen.add(cell)
    known = {spec.name for spec in schema.columns}
    for spec in schema.columns:
        if spec.required and spec.name not in seen:
            errors.append(RowError(line, spec.name, "required column missing from header"))
    if not schema.allow_extra_columns:
        for cell in header:
            if cell not in known:
                errors.append(RowError(line, cell, "unexpected column in header"))
    return errors


def check_header(header: Sequence[str], schema: CsvSchema) -> tuple[RowError, ...]:
    """Return the problems with ``header`` against ``schema``, sorted by message.

    Reports an empty header, duplicate header cells, required columns that are
    absent, and (unless the schema allows extras) unknown header cells.  An
    empty tuple means the header is valid.
    """
    if not isinstance(schema, CsvSchema):
        raise TypeError(f"schema must be a CsvSchema, not {type(schema).__name__}")
    _check_header_cells(header)
    errors = _header_errors(header, schema, 1)
    return tuple(sorted(errors, key=lambda err: (err.column or "", err.message)))


def _row_errors(
    record: list[str], line: int, header: list[str], schema: CsvSchema
) -> tuple[list[RowError], dict[str, Any]]:
    if len(record) != len(header):
        message = f"expected {len(header)} fields, got {len(record)}"
        return [RowError(line, None, message)], {}
    errors: list[RowError] = []
    values: dict[str, Any] = {}
    for spec in schema.columns:
        if spec.name not in header:
            continue
        raw = record[header.index(spec.name)]
        if raw == "":
            if spec.required:
                errors.append(RowError(line, spec.name, "required value is empty"))
            else:
                values[spec.name] = None
            continue
        try:
            values[spec.name] = coerce_value(raw, spec.type)
        except ValueError as exc:
            errors.append(RowError(line, spec.name, str(exc)))
    return errors, values


def validate_csv(
    text: str, schema: CsvSchema, *, delimiter: str = ","
) -> CsvValidationResult:
    """Parse ``text`` as CSV and validate it against ``schema``.

    The first record is the header.  Blank lines are skipped.  If the header has
    any problem, no rows are validated and only the header errors are returned.
    Otherwise each record is checked for field count, empty required cells and
    type coercion.  Malformed CSV (for example an unterminated quote) stops
    parsing and is reported as a :class:`RowError` at the line where it occurred.

    ``delimiter`` must be a single character other than CR, LF or the quote
    character.  Raises ``TypeError`` or ``ValueError`` for invalid arguments.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, not {type(text).__name__}")
    if not isinstance(schema, CsvSchema):
        raise TypeError(f"schema must be a CsvSchema, not {type(schema).__name__}")
    if not isinstance(delimiter, str):
        raise TypeError(f"delimiter must be a str, not {type(delimiter).__name__}")
    if len(delimiter) != 1 or delimiter in "\r\n\"":
        raise ValueError("delimiter must be one character other than CR, LF or '\"'")

    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, strict=True)
    records: list[tuple[int, list[str]]] = []
    parse_errors: list[RowError] = []
    while True:
        try:
            record = next(reader)
        except StopIteration:
            break
        except csv.Error as exc:
            parse_errors.append(RowError(reader.line_num, None, f"malformed CSV: {exc}"))
            break
        if record:
            records.append((reader.line_num, record))

    if parse_errors and not records:
        return CsvValidationResult(header=(), errors=tuple(parse_errors))
    if not records:
        return CsvValidationResult(
            header=(), errors=(RowError(1, None, "header row is empty"),)
        )

    header_line, header_record = records[0]
    header = tuple(header_record)
    header_problems = _header_errors(header_record, schema, header_line)
    if header_problems:
        errors = sorted(
            header_problems + parse_errors,
            key=lambda err: (err.line, err.column or "", err.message),
        )
        return CsvValidationResult(header=header, errors=tuple(errors))

    column_order = {spec.name: index for index, spec in enumerate(schema.columns)}
    rows: list[ValidRow] = []
    errors = list(parse_errors)
    for line, record in records[1:]:
        row_errors, values = _row_errors(record, line, header_record, schema)
        if row_errors:
            errors.extend(row_errors)
        else:
            rows.append(ValidRow(line=line, values=MappingProxyType(values)))
    errors.sort(
        key=lambda err: (err.line, column_order.get(err.column or "", -1), err.message)
    )
    return CsvValidationResult(header=header, rows=tuple(rows), errors=tuple(errors))
