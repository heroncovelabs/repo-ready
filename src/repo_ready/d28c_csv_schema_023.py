"""CSV schema validation (variant d28c-023): header, required columns, coercions.

Stdlib only. Row numbers are 1-based; the header is row 1, data starts at row 2.
"""

from __future__ import annotations

import csv
import io
import math
import re
from dataclasses import dataclass
from datetime import date
from typing import Iterable, Sequence

SUPPORTED_TYPES: tuple[str, ...] = ("str", "int", "float", "bool", "date")

_INT_RE = re.compile(r"[+-]?[0-9]+")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_TRUE = frozenset({"true", "1"})
_FALSE = frozenset({"false", "0"})


@dataclass(frozen=True)
class ColumnSpec:
    name: str
    type: str = "str"
    required: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("column name must be a non-empty string")
        if self.type not in SUPPORTED_TYPES:
            raise ValueError(f"unsupported column type: {self.type!r}")
        if not isinstance(self.required, bool):
            raise ValueError("required must be a bool")


@dataclass(frozen=True)
class CsvSchema:
    columns: tuple[ColumnSpec, ...]
    allow_extra_columns: bool = False

    def __post_init__(self) -> None:
        cols = tuple(self.columns)
        if not cols:
            raise ValueError("schema must define at least one column")
        for col in cols:
            if not isinstance(col, ColumnSpec):
                raise ValueError("columns must be ColumnSpec instances")
        names = [c.name for c in cols]
        if len(set(names)) != len(names):
            raise ValueError("duplicate column name in schema")
        if not isinstance(self.allow_extra_columns, bool):
            raise ValueError("allow_extra_columns must be a bool")
        object.__setattr__(self, "columns", cols)


@dataclass(frozen=True)
class RowError:
    row: int
    column: str
    code: str
    message: str


@dataclass(frozen=True)
class ValidationReport:
    errors: tuple[RowError, ...]
    rows: tuple[dict[str, object], ...]

    @property
    def ok(self) -> bool:
        return not self.errors


def coerce_value(text: str, type_name: str) -> object:
    """Coerce a string to the named type; raise ValueError on failure."""
    if not isinstance(text, str):
        raise ValueError("value must be a string")
    if type_name not in SUPPORTED_TYPES:
        raise ValueError(f"unsupported column type: {type_name!r}")
    if type_name == "str":
        return text
    value = text.strip()
    if type_name == "int":
        if not _INT_RE.fullmatch(value):
            raise ValueError(f"invalid int: {text!r}")
        return int(value)
    if type_name == "float":
        try:
            number = float(value)
        except ValueError:
            raise ValueError(f"invalid float: {text!r}") from None
        if not math.isfinite(number) or not value.isascii():
            raise ValueError(f"invalid float: {text!r}")
        return number
    if type_name == "bool":
        low = value.lower()
        if low in _TRUE:
            return True
        if low in _FALSE:
            return False
        raise ValueError(f"invalid bool: {text!r}")
    if not _DATE_RE.fullmatch(value):
        raise ValueError(f"invalid date: {text!r}")
    return date.fromisoformat(value)


def _check_header(header: Sequence[str], schema: CsvSchema) -> list[RowError]:
    errors: list[RowError] = []
    if not all(isinstance(h, str) for h in header):
        raise ValueError("header must be a sequence of strings")
    if not header:
        return [RowError(1, "", "empty_header", "header row is empty")]
    seen: set[str] = set()
    known = {c.name for c in schema.columns}
    for name in header:
        if name == "":
            errors.append(RowError(1, "", "empty_column_name", "header has an empty column name"))
        elif name in seen:
            errors.append(RowError(1, name, "duplicate_column", f"duplicate column: {name}"))
        elif name not in known and not schema.allow_extra_columns:
            errors.append(RowError(1, name, "unexpected_column", f"unexpected column: {name}"))
        seen.add(name)
    for col in schema.columns:
        if col.required and col.name not in seen:
            errors.append(RowError(1, col.name, "missing_column", f"missing required column: {col.name}"))
    return errors


def _sorted(errors: list[RowError]) -> tuple[RowError, ...]:
    return tuple(sorted(errors, key=lambda e: (e.row, e.column, e.code, e.message)))


def validate_rows(rows: Iterable[Sequence[str]], schema: CsvSchema) -> ValidationReport:
    """Validate header + data rows. Errors are sorted by (row, column, code)."""
    if not isinstance(schema, CsvSchema):
        raise ValueError("schema must be a CsvSchema")
    if isinstance(rows, (str, bytes)):
        raise ValueError("rows must be an iterable of sequences of strings")
    materialised = list(rows)
    for r in materialised:
        if not isinstance(r, (list, tuple)):
            raise ValueError("each row must be a list or tuple of strings")
        if not all(isinstance(v, str) for v in r):
            raise ValueError("row values must be strings")
    if not materialised:
        return ValidationReport((RowError(1, "", "empty_input", "no header row"),), ())
    header = list(materialised[0])
    errors = _check_header(header, schema)
    if any(e.code in ("empty_header", "empty_column_name", "duplicate_column") for e in errors):
        return ValidationReport(_sorted(errors), ())
    specs = {c.name: c for c in schema.columns}
    out: list[dict[str, object]] = []
    for offset, raw in enumerate(materialised[1:]):
        rownum = offset + 2
        if len(raw) == 0 or (len(raw) == 1 and raw[0] == "" and len(header) != 1):
            continue  # blank line
        if len(raw) != len(header):
            errors.append(
                RowError(rownum, "", "field_count", f"expected {len(header)} fields, got {len(raw)}")
            )
            continue
        record: dict[str, object] = {}
        for name, text in zip(header, raw):
            spec = specs.get(name)
            if spec is None:
                record[name] = text
                continue
            if text.strip() == "":
                if spec.required:
                    errors.append(RowError(rownum, name, "required_value", f"{name} is required"))
                record[name] = None
                continue
            try:
                record[name] = coerce_value(text, spec.type)
            except ValueError:
                errors.append(RowError(rownum, name, "invalid_value", f"{name}: invalid {spec.type} {text!r}"))
                record[name] = None
        out.append(record)
    return ValidationReport(_sorted(errors), tuple(out))


def validate_csv_text(text: str, schema: CsvSchema) -> ValidationReport:
    """Parse CSV text with the stdlib csv module and validate it."""
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    try:
        rows = list(csv.reader(io.StringIO(text, newline=""), strict=True))
    except csv.Error as exc:
        raise ValueError(f"malformed CSV: {exc}") from None
    return validate_rows(rows, schema)


def render_report(report: ValidationReport) -> str:
    """Deterministic plain-text report."""
    if report.ok:
        return f"OK: {len(report.rows)} rows\n"
    lines = [f"{len(report.errors)} errors"]
    for e in report.errors:
        lines.append(f"row {e.row} [{e.column or '-'}] {e.code}: {e.message}")
    return "\n".join(lines) + "\n"
