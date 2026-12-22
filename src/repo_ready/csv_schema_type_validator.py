"""Validate RFC 4180 CSV rows against a declarative column type schema.

Pure standard library.  :func:`validate_csv` parses CSV text, checks every
data cell against the declared column type and returns a
:class:`CsvValidationResult` holding the typed rows that passed and every
:class:`CsvCellError` found, in row then column order.

The schema
----------
``schema`` maps column names to type declarations.  A declaration is one of
:data:`TYPES`, optionally suffixed with ``?`` to mark the column optional
(an empty cell then becomes ``None`` instead of an error):

- ``"int"``: ASCII digits with an optional sign, parsed to :class:`int`;
- ``"decimal"``: digits with an optional sign and fractional part (no
  exponent, ``NaN`` or ``Infinity``), parsed to :class:`decimal.Decimal`;
- ``"bool"``: ``true``/``false``, ``yes``/``no`` or ``1``/``0``,
  case-insensitive, parsed to :class:`bool`;
- ``"date"``: an ISO 8601 calendar date ``YYYY-MM-DD``, parsed to
  :class:`datetime.date`;
- ``"str"``: any text, kept as-is.

Values are never stripped, so surrounding whitespace makes a typed cell
invalid.  A malformed schema raises :class:`TypeError` (wrong type) or
:class:`ValueError` (empty schema, empty name or unknown type).

The CSV
-------
The first record is the header.  Its names must be unique and include every
schema column; extra columns are allowed and ignored.  Every data record must have as
many fields as the header, otherwise a single row-level error is reported for
it.  Quoting errors make the text unparseable and raise :class:`ValueError`.

Errors carry the 1-based data ``row`` (the first record after the header is
row 1), the physical ``line`` the record starts on, the ``column`` name
(``""`` for row-level errors), the raw ``value`` and a ``message``.
"""

from __future__ import annotations

import csv
import io
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Union

__all__ = [
    "TYPES",
    "CellValue",
    "ColumnSpec",
    "CsvCellError",
    "CsvValidationResult",
    "parse_schema",
    "validate_csv",
]

#: Supported column types.
TYPES: tuple[str, ...] = ("int", "decimal", "bool", "date", "str")

CellValue = Union[int, Decimal, bool, date, str, None]

_INT_RE = re.compile(r"[+-]?[0-9]+")
_DECIMAL_RE = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_BOOL_VALUES: dict[str, bool] = {
    "true": True,
    "yes": True,
    "1": True,
    "false": False,
    "no": False,
    "0": False,
}


@dataclass(frozen=True)
class ColumnSpec:
    """One declared column: its name, type and whether a value is required."""

    name: str
    type: str
    required: bool = True


@dataclass(frozen=True)
class CsvCellError:
    """A validation error located at a data row and column."""

    row: int
    line: int
    column: str
    value: str
    message: str


@dataclass(frozen=True)
class CsvValidationResult:
    """Typed rows that passed validation and every error found."""

    rows: tuple[dict[str, CellValue], ...]
    errors: tuple[CsvCellError, ...]

    @property
    def ok(self) -> bool:
        return not self.errors


def _parse_int(value: str) -> int:
    if not _INT_RE.fullmatch(value):
        raise ValueError("expected an integer")
    return int(value)


def _parse_decimal(value: str) -> Decimal:
    if not _DECIMAL_RE.fullmatch(value):
        raise ValueError("expected a decimal number")
    return Decimal(value)


def _parse_bool(value: str) -> bool:
    try:
        return _BOOL_VALUES[value.lower()]
    except KeyError:
        raise ValueError("expected a boolean (true/false, yes/no, 1/0)") from None


def _parse_date(value: str) -> date:
    if not _DATE_RE.fullmatch(value):
        raise ValueError("expected an ISO date YYYY-MM-DD")
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise ValueError("not a valid calendar date") from None


def _parse_str(value: str) -> str:
    return value


_PARSERS: dict[str, Callable[[str], CellValue]] = {
    "int": _parse_int,
    "decimal": _parse_decimal,
    "bool": _parse_bool,
    "date": _parse_date,
    "str": _parse_str,
}


def parse_schema(schema: Mapping[str, str]) -> tuple[ColumnSpec, ...]:
    """Turn a ``{name: "type" | "type?"}`` mapping into column specs."""
    if not isinstance(schema, Mapping):
        raise TypeError("schema must be a mapping of column names to types")
    if not schema:
        raise ValueError("schema must declare at least one column")
    specs: list[ColumnSpec] = []
    for name, declaration in schema.items():
        if not isinstance(name, str):
            raise TypeError(f"column name must be a string, got {type(name).__name__}")
        if not name:
            raise ValueError("column name must not be empty")
        if not isinstance(declaration, str):
            raise TypeError(
                f"type of column {name!r} must be a string, got {type(declaration).__name__}"
            )
        required = not declaration.endswith("?")
        type_name = declaration if required else declaration[:-1]
        if type_name not in TYPES:
            raise ValueError(
                f"unknown type {declaration!r} for column {name!r}; expected one of {TYPES}"
            )
        specs.append(ColumnSpec(name=name, type=type_name, required=required))
    return tuple(specs)


def _read_records(text: str) -> list[tuple[int, list[str]]]:
    """Parse CSV text into ``(start_line, fields)`` records."""
    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    records: list[tuple[int, list[str]]] = []
    while True:
        start_line = reader.line_num + 1
        try:
            fields = next(reader)
        except StopIteration:
            return records
        except csv.Error as exc:
            raise ValueError(f"malformed CSV at line {reader.line_num}: {exc}") from None
        records.append((start_line, fields))


def _header_positions(header: list[str], specs: tuple[ColumnSpec, ...]) -> dict[str, int]:
    duplicates = sorted({name for name in header if header.count(name) > 1})
    if duplicates:
        raise ValueError(f"duplicate header columns: {', '.join(duplicates)}")
    positions = {name: index for index, name in enumerate(header)}
    missing = [spec.name for spec in specs if spec.name not in positions]
    if missing:
        raise ValueError(f"header is missing schema columns: {', '.join(missing)}")
    return positions


def validate_csv(text: str, schema: Mapping[str, str]) -> CsvValidationResult:
    """Validate CSV ``text`` against ``schema``; see the module docstring."""
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}")
    specs = parse_schema(schema)
    records = _read_records(text)
    if not records:
        raise ValueError("CSV has no header row")
    header = records[0][1]
    positions = _header_positions(header, specs)
    # Check cells in left-to-right header order so errors read naturally.
    ordered_specs = sorted(specs, key=lambda spec: positions[spec.name])

    rows: list[dict[str, CellValue]] = []
    errors: list[CsvCellError] = []
    for row_number, (line, fields) in enumerate(records[1:], start=1):
        if len(fields) != len(header):
            errors.append(
                CsvCellError(
                    row=row_number,
                    line=line,
                    column="",
                    value="",
                    message=f"expected {len(header)} fields, got {len(fields)}",
                )
            )
            continue
        row_errors: list[CsvCellError] = []
        typed: dict[str, CellValue] = {}
        for spec in ordered_specs:
            raw = fields[positions[spec.name]]
            if raw == "":
                if spec.required:
                    row_errors.append(
                        CsvCellError(row_number, line, spec.name, raw, "value is required")
                    )
                typed[spec.name] = None
                continue
            try:
                typed[spec.name] = _PARSERS[spec.type](raw)
            except ValueError as exc:
                row_errors.append(CsvCellError(row_number, line, spec.name, raw, str(exc)))
        if row_errors:
            errors.extend(row_errors)
        else:
            rows.append({spec.name: typed[spec.name] for spec in specs})
    return CsvValidationResult(rows=tuple(rows), errors=tuple(errors))
