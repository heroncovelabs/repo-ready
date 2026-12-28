"""Deterministic CSV header, required-column and type validation (stdlib only).

``validate_csv_text`` parses CSV text with :mod:`csv`, checks the header row
against a :class:`CsvSchema` and coerces every data cell to the declared type.

Rules:

- The first non-blank record is the header.  Header cells are stripped.
  Empty header names and duplicate names are header errors, as is a missing
  *required* column.  Unknown extra columns are ignored.
- Blank lines (empty or whitespace-only lines) are skipped everywhere.  A row
  of empty cells such as ``,,,`` is a data row and is validated normally.
- When the header has errors, no data rows are validated; the report carries
  only the header errors.
- Data rows are numbered from 1 (the header is not counted).  A row whose
  field count differs from the header is reported as a record-level
  :class:`RowError` (column ``""``) and skipped.
- Cells are stripped.  An empty cell is ``None`` for optional columns and a
  :class:`RowError` for required columns.  Other cells are coerced with
  :func:`coerce_value`; failures become :class:`RowError` entries.
- ``rows`` holds only the rows without errors, in input order, as dicts keyed
  by schema column name (schema order).  ``row_errors`` is ordered by row
  number, then schema column order.

Malformed CSV syntax raises :class:`ValueError`; wrong argument types raise
:class:`TypeError`; invalid schema definitions raise :class:`ValueError`.
"""

from __future__ import annotations

import csv
import io
import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field

SUPPORTED_TYPES = frozenset({"str", "int", "float", "bool"})

_INT_RE = re.compile(r"[+-]?[0-9]+\Z")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\Z")
_TRUE_WORDS = frozenset({"true", "yes", "1"})
_FALSE_WORDS = frozenset({"false", "no", "0"})


@dataclass(frozen=True)
class ColumnSpec:
    """One expected column: its header ``name``, value ``type`` and ``required`` flag."""

    name: str
    type: str = "str"
    required: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise TypeError("column name must be a string")
        if not self.name or self.name != self.name.strip():
            raise ValueError("column name must be non-empty without surrounding whitespace")
        if not isinstance(self.type, str):
            raise TypeError("column type must be a string")
        if self.type not in SUPPORTED_TYPES:
            raise ValueError(f"unsupported column type: {self.type!r}")
        if not isinstance(self.required, bool):
            raise TypeError("column required flag must be a bool")


@dataclass(frozen=True)
class CsvSchema:
    """Ordered, non-empty collection of :class:`ColumnSpec` with unique names."""

    columns: tuple[ColumnSpec, ...] = field(default=())

    def __post_init__(self) -> None:
        if not isinstance(self.columns, (tuple, list)):
            raise TypeError("columns must be a tuple of ColumnSpec")
        columns = tuple(self.columns)
        if not columns:
            raise ValueError("schema must declare at least one column")
        for spec in columns:
            if not isinstance(spec, ColumnSpec):
                raise TypeError("columns must contain only ColumnSpec instances")
        names = [spec.name for spec in columns]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(f"duplicate schema column names: {', '.join(duplicates)}")
        object.__setattr__(self, "columns", columns)


@dataclass(frozen=True)
class RowError:
    """A validation failure. ``row_number`` is 1-based (header excluded)."""

    row_number: int
    column: str
    message: str


@dataclass(frozen=True)
class CsvValidationReport:
    """Result of :func:`validate_csv_text`."""

    header: tuple[str, ...]
    header_errors: tuple[str, ...]
    rows: tuple[dict[str, object], ...]
    row_errors: tuple[RowError, ...]

    @property
    def ok(self) -> bool:
        """Return ``True`` when there are no header or row errors."""
        return not self.header_errors and not self.row_errors


def coerce_value(raw: str, type_name: str) -> object:
    """Coerce the stripped, non-empty cell ``raw`` to ``type_name``.

    - ``str``: returned unchanged.
    - ``int``: optional sign followed by ASCII digits.
    - ``float``: decimal number (optional sign, fraction and exponent); ``nan``
      and infinities are rejected.
    - ``bool``: case-insensitive ``true/yes/1`` or ``false/no/0``.

    Raises :class:`ValueError` for values that do not fit the type and
    :class:`TypeError` for non-string arguments.
    """
    if not isinstance(raw, str) or not isinstance(type_name, str):
        raise TypeError("raw value and type name must be strings")
    if type_name not in SUPPORTED_TYPES:
        raise ValueError(f"unsupported column type: {type_name!r}")
    if type_name == "str":
        return raw
    if type_name == "int":
        if not _INT_RE.match(raw):
            raise ValueError(f"not an integer: {raw!r}")
        return int(raw)
    if type_name == "float":
        if not _FLOAT_RE.match(raw):
            raise ValueError(f"not a finite float: {raw!r}")
        value = float(raw)
        if not math.isfinite(value):
            raise ValueError(f"not a finite float: {raw!r}")
        return value
    lowered = raw.lower()
    if lowered in _TRUE_WORDS:
        return True
    if lowered in _FALSE_WORDS:
        return False
    raise ValueError(f"not a boolean: {raw!r}")


def validate_header(header: Sequence[str], schema: CsvSchema) -> tuple[str, ...]:
    """Return the header errors for ``header`` cells checked against ``schema``.

    Errors are reported in this order: empty names (by position), duplicate
    names (first occurrence order), then missing required columns (schema
    order).  An empty tuple means the header is acceptable.
    """
    if not isinstance(schema, CsvSchema):
        raise TypeError("schema must be a CsvSchema")
    if isinstance(header, (str, bytes)) or not isinstance(header, Sequence):
        raise TypeError("header must be a sequence of strings")
    names: list[str] = []
    for position, cell in enumerate(header):
        if not isinstance(cell, str):
            raise TypeError(f"header cell {position} must be a string")
        names.append(cell.strip())

    errors: list[str] = []
    counts = Counter(names)
    reported: set[str] = set()
    for position, name in enumerate(names):
        if not name:
            errors.append(f"empty column name at position {position}")
        elif counts[name] > 1 and name not in reported:
            reported.add(name)
            errors.append(f"duplicate column: {name}")
    for spec in schema.columns:
        if spec.required and spec.name not in counts:
            errors.append(f"missing required column: {spec.name}")
    return tuple(errors)


def validate_csv_text(text: str, schema: CsvSchema) -> CsvValidationReport:
    """Validate CSV ``text`` against ``schema`` and return a deterministic report.

    See the module docstring for the rules.  Empty or blank-only text yields a
    report whose only header error is ``"header row is missing"``.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if not isinstance(schema, CsvSchema):
        raise TypeError("schema must be a CsvSchema")
    try:
        records = [
            record
            for record in csv.reader(io.StringIO(text, newline=""))
            if not (len(record) == 0 or (len(record) == 1 and not record[0].strip()))
        ]
    except csv.Error as exc:
        raise ValueError(f"malformed CSV: {exc}") from exc

    if not records:
        return CsvValidationReport((), ("header row is missing",), (), ())

    header_cells = records[0]
    header = tuple(cell.strip() for cell in header_cells)
    header_errors = validate_header(header_cells, schema)
    if header_errors:
        return CsvValidationReport(header, header_errors, (), ())

    index = {name: position for position, name in enumerate(header)}
    rows: list[dict[str, object]] = []
    row_errors: list[RowError] = []
    width = len(header)
    for row_number, cells in enumerate(records[1:], start=1):
        if len(cells) != width:
            row_errors.append(
                RowError(row_number, "", f"expected {width} fields, found {len(cells)}")
            )
            continue
        row: dict[str, object] = {}
        valid = True
        for spec in schema.columns:
            if spec.name not in index:
                row[spec.name] = None
                continue
            raw = cells[index[spec.name]].strip()
            if not raw:
                if spec.required:
                    row_errors.append(RowError(row_number, spec.name, "value is required"))
                    valid = False
                row[spec.name] = None
                continue
            try:
                row[spec.name] = coerce_value(raw, spec.type)
            except ValueError:
                row_errors.append(
                    RowError(row_number, spec.name, f"expected {spec.type}, found {raw!r}")
                )
                valid = False
        if valid:
            rows.append(row)
    return CsvValidationReport(header, (), tuple(rows), tuple(row_errors))
