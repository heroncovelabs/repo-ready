"""Validate RFC-4180 CSV text against a declarative column type schema.

``validate_csv`` parses CSV text with the standard :mod:`csv` module (comma
delimiter, double-quote quoting, ``strict`` mode), treats the first record as
the header and checks every data cell against the :class:`ColumnSpec` declared
for its column.  Supported types are:

- ``"int"``: optional sign followed by ASCII digits (``-12``, ``+7``);
- ``"decimal"``: optional sign, ASCII digits with an optional fractional part
  (``3.50``, ``-.5``); exponents, ``NaN`` and ``Infinity`` are rejected;
- ``"bool"``: ``true``/``false`` (case-insensitive) or ``1``/``0``;
- ``"date"``: ISO 8601 calendar date in ``YYYY-MM-DD`` form.

Cells are never trimmed, so surrounding whitespace makes a value invalid.  An
empty cell is an error for required columns and accepted for optional ones.

Problems with individual records are collected as :class:`CellError` values in
deterministic order (record number, then header position).  Problems that make
the whole input unusable -- an invalid schema, malformed CSV, an empty input or
a header that does not match the schema -- raise :class:`CsvSchemaError`.
"""

from __future__ import annotations

import csv
import io
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Literal, get_args

ColumnType = Literal["int", "decimal", "bool", "date"]
SUPPORTED_TYPES: frozenset[str] = frozenset(get_args(ColumnType))

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_INT_RE = re.compile(r"[+-]?[0-9]+")
_DECIMAL_RE = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_TRUE_VALUES = frozenset({"true", "1"})
_FALSE_VALUES = frozenset({"false", "0"})


class CsvSchemaError(ValueError):
    """Raised when the schema or the CSV input as a whole is invalid."""


@dataclass(frozen=True)
class ColumnSpec:
    """Declares the expected type of the header column called ``name``."""

    name: str
    type: ColumnType
    required: bool = True


@dataclass(frozen=True)
class CellError:
    """A single validation problem.

    ``row`` is the 1-based CSV record number, counting the header as record 1.
    ``column`` is the header name of the offending cell, or ``None`` when the
    whole record is wrong (for example, it has the wrong number of fields).
    """

    row: int
    column: str | None
    value: str
    message: str


@dataclass(frozen=True)
class ValidationReport:
    """Result of :func:`validate_csv`."""

    rows_checked: int
    errors: tuple[CellError, ...]

    @property
    def ok(self) -> bool:
        """Return ``True`` when no cell failed validation."""
        return not self.errors


def _parse_int(value: str) -> int:
    if not _INT_RE.fullmatch(value):
        raise ValueError(f"expected an integer, got {value!r}")
    return int(value)


def _parse_decimal(value: str) -> Decimal:
    if not _DECIMAL_RE.fullmatch(value):
        raise ValueError(f"expected a decimal number, got {value!r}")
    return Decimal(value)


def _parse_bool(value: str) -> bool:
    lowered = value.lower()
    if lowered in _TRUE_VALUES:
        return True
    if lowered in _FALSE_VALUES:
        return False
    raise ValueError(f"expected a boolean (true/false/1/0), got {value!r}")


def _parse_date(value: str) -> date:
    if not _DATE_RE.fullmatch(value):
        raise ValueError(f"expected an ISO date (YYYY-MM-DD), got {value!r}")
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise ValueError(f"invalid calendar date {value!r}") from None


_PARSERS: dict[str, Callable[[str], object]] = {
    "int": _parse_int,
    "decimal": _parse_decimal,
    "bool": _parse_bool,
    "date": _parse_date,
}


def parse_cell(value: str, column_type: ColumnType) -> object:
    """Convert ``value`` to the Python type for ``column_type``.

    Raises :class:`ValueError` with a descriptive message when ``value`` is not
    a valid literal of that type, and :class:`CsvSchemaError` for an unknown
    ``column_type``.
    """
    parser = _PARSERS.get(column_type)
    if parser is None:
        raise CsvSchemaError(f"unsupported column type {column_type!r}")
    return parser(value)


def _check_schema(schema: Sequence[ColumnSpec]) -> dict[str, ColumnSpec]:
    if not schema:
        raise CsvSchemaError("schema must declare at least one column")
    specs: dict[str, ColumnSpec] = {}
    for spec in schema:
        if not isinstance(spec, ColumnSpec):
            raise CsvSchemaError(f"schema entries must be ColumnSpec, got {spec!r}")
        if not spec.name:
            raise CsvSchemaError("column names must be non-empty")
        if spec.type not in SUPPORTED_TYPES:
            raise CsvSchemaError(
                f"unsupported column type {spec.type!r} for column {spec.name!r}"
            )
        if spec.name in specs:
            raise CsvSchemaError(f"duplicate schema column {spec.name!r}")
        specs[spec.name] = spec
    return specs


def _check_header(
    header: list[str], specs: dict[str, ColumnSpec], allow_extra_columns: bool
) -> None:
    seen: set[str] = set()
    for name in header:
        if name in seen:
            raise CsvSchemaError(f"duplicate header column {name!r}")
        seen.add(name)
    missing = [name for name in specs if name not in seen]
    if missing:
        raise CsvSchemaError(f"header is missing columns: {', '.join(missing)}")
    if not allow_extra_columns:
        extra = [name for name in header if name not in specs]
        if extra:
            raise CsvSchemaError(f"header has unexpected columns: {', '.join(extra)}")


def _validate_record(
    row: int, record: list[str], header: list[str], specs: dict[str, ColumnSpec]
) -> list[CellError]:
    if len(record) != len(header):
        return [
            CellError(
                row=row,
                column=None,
                value=",".join(record),
                message=f"expected {len(header)} fields, got {len(record)}",
            )
        ]
    errors: list[CellError] = []
    for name, value in zip(header, record):
        spec = specs.get(name)
        if spec is None:
            continue
        if value == "":
            if spec.required:
                errors.append(CellError(row, name, value, "missing required value"))
            continue
        try:
            parse_cell(value, spec.type)
        except ValueError as exc:
            errors.append(CellError(row, name, value, str(exc)))
    return errors


def validate_csv(
    text: str, schema: Sequence[ColumnSpec], *, allow_extra_columns: bool = False
) -> ValidationReport:
    """Validate every data record of ``text`` against ``schema``.

    Header columns not declared in ``schema`` raise :class:`CsvSchemaError`
    unless ``allow_extra_columns`` is true, in which case they are ignored.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")
    specs = _check_schema(schema)
    if text.startswith(_BOM):
        text = text[len(_BOM) :]

    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    try:
        records = list(reader)
    except csv.Error as exc:
        raise CsvSchemaError(f"malformed CSV near line {reader.line_num}: {exc}") from None
    if not records:
        raise CsvSchemaError("CSV input is empty; a header row is required")

    header = records[0]
    _check_header(header, specs, allow_extra_columns)

    errors: list[CellError] = []
    for row, record in enumerate(records[1:], start=2):
        errors.extend(_validate_record(row, record, header, specs))
    return ValidationReport(rows_checked=len(records) - 1, errors=tuple(errors))
