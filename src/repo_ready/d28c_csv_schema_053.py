"""Validate CSV text against a declared column schema (variant d28c-053).

A :class:`CsvSchema` lists :class:`ColumnSpec` entries, each with a name, a
target type (``str``, ``int``, ``float`` or ``bool``), whether the column must
appear in the header, and whether empty cells are allowed.  ``validate_csv``
checks the header row first; when the header is sound, every data record is
checked for its field count and each cell is coerced to its column type.

Problems are collected as :class:`CsvError` values rather than raised, so one
call reports everything wrong with a document.  Errors are sorted by record
number, then by column position, then by code, so identical input always
yields an identical report.  Invalid *arguments* (a malformed schema, non-text
input) raise ``TypeError`` or ``ValueError`` instead.  Only the standard
library is used.
"""

from __future__ import annotations

import csv
import io
import math
import re
from dataclasses import dataclass, field, replace
from typing import Union

__all__ = [
    "COLUMN_TYPES",
    "CellValue",
    "ColumnSpec",
    "CsvError",
    "CsvReport",
    "CsvSchema",
    "coerce_value",
    "validate_csv",
    "validate_header",
]

COLUMN_TYPES = ("str", "int", "float", "bool")
HEADER_ROW = 1

_TRUE_WORDS = frozenset({"true", "yes", "1"})
_FALSE_WORDS = frozenset({"false", "no", "0"})
_INT_RE = re.compile(r"[+-]?[0-9]+")

CellValue = Union[str, int, float, bool, None]


@dataclass(frozen=True)
class ColumnSpec:
    """One expected column: its header name, type and presence rules."""

    name: str
    type: str = "str"
    required: bool = True
    nullable: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise TypeError("column name must be a string")
        if not self.name.strip():
            raise ValueError("column name must not be blank")
        if self.name != self.name.strip():
            raise ValueError(f"column name {self.name!r} has surrounding whitespace")
        if self.type not in COLUMN_TYPES:
            raise ValueError(f"column type must be one of {COLUMN_TYPES}, got {self.type!r}")
        if not isinstance(self.required, bool) or not isinstance(self.nullable, bool):
            raise TypeError("required and nullable must be booleans")


@dataclass(frozen=True)
class CsvSchema:
    """An ordered set of uniquely named columns."""

    columns: tuple[ColumnSpec, ...]
    allow_extra_columns: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.columns, tuple):
            raise TypeError("columns must be a tuple of ColumnSpec")
        if not self.columns:
            raise ValueError("schema must declare at least one column")
        seen: set[str] = set()
        for column in self.columns:
            if not isinstance(column, ColumnSpec):
                raise TypeError("columns must contain only ColumnSpec values")
            if column.name in seen:
                raise ValueError(f"duplicate column {column.name!r} in schema")
            seen.add(column.name)
        if not isinstance(self.allow_extra_columns, bool):
            raise TypeError("allow_extra_columns must be a boolean")

    def column(self, name: str) -> ColumnSpec | None:
        """Return the spec named ``name``, or ``None`` if it is not declared."""
        for column in self.columns:
            if column.name == name:
                return column
        return None


@dataclass(frozen=True, order=True)
class CsvError:
    """A single problem found in the document.

    ``row`` is the 1-based record number (the header is record 1) and
    ``column`` is the 0-based field position, or ``-1`` when the problem
    concerns the whole record or a column absent from the header.
    """

    row: int
    column: int
    code: str
    name: str = ""
    message: str = field(default="", compare=False)


@dataclass(frozen=True)
class CsvReport:
    """The outcome of ``validate_csv``: coerced records plus sorted errors."""

    header: tuple[str, ...]
    rows: tuple[dict[str, CellValue], ...]
    errors: tuple[CsvError, ...]

    @property
    def ok(self) -> bool:
        return not self.errors


def coerce_value(raw: str, column_type: str) -> int | float | bool | str:
    """Convert stripped cell text ``raw`` to ``column_type``.

    Raises ``ValueError`` when the text is not a valid literal of that type.
    Floats must be finite; booleans accept true/false, yes/no and 1/0 in any
    letter case.
    """
    if not isinstance(raw, str):
        raise TypeError("raw value must be a string")
    if column_type not in COLUMN_TYPES:
        raise ValueError(f"column type must be one of {COLUMN_TYPES}, got {column_type!r}")
    text = raw.strip()
    if column_type == "str":
        return text
    if column_type == "int":
        if not _INT_RE.fullmatch(text):
            raise ValueError(f"{raw!r} is not an integer")
        return int(text)
    if column_type == "float":
        try:
            number = float(text)
        except ValueError:
            raise ValueError(f"{raw!r} is not a number") from None
        if not math.isfinite(number):
            raise ValueError(f"{raw!r} is not a finite number")
        return number
    lowered = text.lower()
    if lowered in _TRUE_WORDS:
        return True
    if lowered in _FALSE_WORDS:
        return False
    raise ValueError(f"{raw!r} is not a boolean")


def validate_header(header: list[str] | tuple[str, ...], schema: CsvSchema) -> list[CsvError]:
    """Check ``header`` names against ``schema`` and return sorted errors.

    Reports blank names, duplicates, undeclared names (unless the schema
    allows extras) and required columns that are missing.
    """
    if not isinstance(schema, CsvSchema):
        raise TypeError("schema must be a CsvSchema")
    if not isinstance(header, (list, tuple)) or not all(isinstance(n, str) for n in header):
        raise TypeError("header must be a sequence of strings")
    errors: list[CsvError] = []
    seen: set[str] = set()
    for index, raw_name in enumerate(header):
        name = raw_name.strip()
        if not name:
            errors.append(CsvError(HEADER_ROW, index, "blank_column", "", "header name is blank"))
            continue
        if name in seen:
            errors.append(
                CsvError(HEADER_ROW, index, "duplicate_column", name, f"column {name!r} repeats")
            )
            continue
        seen.add(name)
        if schema.column(name) is None and not schema.allow_extra_columns:
            message = f"column {name!r} is not declared"
            errors.append(CsvError(HEADER_ROW, index, "unexpected_column", name, message))
    for spec in schema.columns:
        if spec.required and spec.name not in seen:
            message = f"required column {spec.name!r} is missing"
            errors.append(CsvError(HEADER_ROW, -1, "missing_column", spec.name, message))
    return sorted(errors)


def validate_csv(text: str, schema: CsvSchema, *, delimiter: str = ",") -> CsvReport:
    """Parse ``text`` as CSV and validate it against ``schema``.

    Blank lines are skipped but still counted.  When the header has errors,
    data records are not examined.  Records with errors are left out of
    ``rows``; every other record is returned as a dict of coerced values
    keyed by declared column name in schema order.  Undeclared extra columns
    are dropped; empty nullable cells and optional columns absent from the
    header become ``None``.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if not isinstance(schema, CsvSchema):
        raise TypeError("schema must be a CsvSchema")
    if not isinstance(delimiter, str) or len(delimiter) != 1 or delimiter in "\r\n\"":
        raise ValueError("delimiter must be a single character other than a quote or newline")

    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, strict=True)
    records: list[tuple[int, list[str]]] = []
    try:
        for record_number, record in enumerate(reader, start=1):
            records.append((record_number, record))
    except csv.Error as exc:
        message = f"cannot parse record: {exc}"
        return CsvReport((), (), (CsvError(len(records) + 1, -1, "malformed_record", "", message),))

    records = [(number, record) for number, record in records if record]
    if not records:
        return CsvReport((), (), (CsvError(HEADER_ROW, -1, "empty_input", "", "no header row"),))

    header_number, raw_header = records[0]
    header = tuple(name.strip() for name in raw_header)
    header_errors = [replace(e, row=header_number) for e in validate_header(raw_header, schema)]
    if header_errors:
        return CsvReport(header, (), tuple(header_errors))

    errors: list[CsvError] = []
    rows: list[dict[str, CellValue]] = []
    for record_number, record in records[1:]:
        record_errors = _check_record(record_number, record, header, schema)
        if record_errors:
            errors.extend(record_errors)
        else:
            rows.append(_coerce_record(record, header, schema))
    return CsvReport(header, tuple(rows), tuple(sorted(errors)))


def _check_record(
    number: int, record: list[str], header: tuple[str, ...], schema: CsvSchema
) -> list[CsvError]:
    if len(record) != len(header):
        message = f"expected {len(header)} fields, found {len(record)}"
        return [CsvError(number, -1, "field_count", "", message)]
    errors: list[CsvError] = []
    for index, (name, raw) in enumerate(zip(header, record)):
        spec = schema.column(name)
        if spec is None:
            continue
        if not raw.strip():
            if not spec.nullable:
                message = f"{name!r} must not be empty"
                errors.append(CsvError(number, index, "empty_value", name, message))
            continue
        try:
            coerce_value(raw, spec.type)
        except ValueError as exc:
            errors.append(CsvError(number, index, "invalid_type", name, str(exc)))
    return errors


def _coerce_record(
    record: list[str], header: tuple[str, ...], schema: CsvSchema
) -> dict[str, CellValue]:
    cells = dict(zip(header, record))
    values: dict[str, CellValue] = {}
    for spec in schema.columns:
        raw = cells.get(spec.name, "")
        values[spec.name] = coerce_value(raw, spec.type) if raw.strip() else None
    return values
