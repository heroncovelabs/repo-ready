"""Deterministic CSV schema profiling and data-quality anomaly detection.

The input is CSV *text*; parsing uses only the stdlib :mod:`csv` module.  The
first non-blank record is the header.  Blank lines are skipped and are not
counted as rows.

Per column the profiler reports:

* ``inferred_type`` - one of ``int``, ``float``, ``bool``, ``iso_date`` or
  ``string`` (``None`` when the column has no non-null cell).  Each non-null
  cell is classified individually.  The most common type decides the column
  type; ties go to the more general type (``string`` first).  ``int`` cells
  count as ``float`` once the column holds at least one ``float`` cell.
* ``null_rate``, ``non_null``, ``nulls`` - a cell is null when it is empty or
  whitespace-only.  Cells missing from a ragged short row are null.
* ``distinct`` - number of distinct stripped non-null values.
* ``min`` / ``max`` - bounds over the conforming cells (numeric for int and
  float, ISO text for dates, lexicographic for strings, ``None`` for bool).

Anomalies:

* ``ragged_rows`` - data rows whose field count differs from the header.
* ``duplicate_headers`` - header names that occur more than once.
* ``high_null_columns`` - columns whose null rate is strictly above the
  threshold.
* ``type_drift`` - every non-null cell whose type differs from its column's
  inferred type, with its exact 1-based physical line number.

Line numbers refer to the physical line where each record starts.  Output is
ordered by column position and by line number, so identical input always
produces identical JSON.  Input values are not echoed in anomaly records.
"""

from __future__ import annotations

import csv
import datetime as _dt
import io
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

DEFAULT_HIGH_NULL_THRESHOLD = 0.5
COLUMN_TYPES = ("int", "float", "bool", "iso_date", "string")
# Tie-break order when two types have the same count: most general first.
_TIE_ORDER = ("string", "iso_date", "bool", "float", "int")

_INT_RE = re.compile(r"[+-]?[0-9]+")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+\.[0-9]*|\.[0-9]+|[0-9]+)(?:[eE][+-]?[0-9]+)?")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


def classify_value(value: str) -> str:
    """Return the type name of one non-null cell (already stripped)."""
    lowered = value.lower()
    if lowered in ("true", "false"):
        return "bool"
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value) and math.isfinite(float(value)):
        return "float"
    if _DATE_RE.fullmatch(value):
        try:
            _dt.date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _decide_type(counts: Counter[str]) -> str | None:
    """Pick the column type from per-cell type counts."""
    merged: Counter[str] = Counter(counts)
    if merged["float"] and merged["int"]:
        merged["float"] += merged.pop("int")
    if not merged:
        return None
    best = max(merged.values())
    for name in _TIE_ORDER:
        if merged.get(name, 0) == best:
            return name
    return None  # pragma: no cover - unreachable


@dataclass(frozen=True)
class ColumnProfile:
    index: int
    name: str
    inferred_type: str | None
    non_null: int
    nulls: int
    null_rate: float
    distinct: int
    min: Any
    max: Any

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "name": self.name,
            "inferred_type": self.inferred_type,
            "non_null": self.non_null,
            "nulls": self.nulls,
            "null_rate": self.null_rate,
            "distinct": self.distinct,
            "min": self.min,
            "max": self.max,
        }


@dataclass(frozen=True)
class RaggedRow:
    line: int
    expected: int
    actual: int

    def to_dict(self) -> dict[str, Any]:
        return {"line": self.line, "expected": self.expected, "actual": self.actual}


@dataclass(frozen=True)
class DuplicateHeader:
    name: str
    indices: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "indices": list(self.indices)}


@dataclass(frozen=True)
class TypeDrift:
    line: int
    index: int
    name: str
    expected: str
    actual: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "line": self.line,
            "index": self.index,
            "name": self.name,
            "expected": self.expected,
            "actual": self.actual,
        }


@dataclass(frozen=True)
class CsvProfile:
    row_count: int
    columns: tuple[ColumnProfile, ...]
    ragged_rows: tuple[RaggedRow, ...]
    duplicate_headers: tuple[DuplicateHeader, ...]
    high_null_columns: tuple[str, ...]
    type_drift: tuple[TypeDrift, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "row_count": self.row_count,
            "columns": [column.to_dict() for column in self.columns],
            "anomalies": {
                "ragged_rows": [row.to_dict() for row in self.ragged_rows],
                "duplicate_headers": [dup.to_dict() for dup in self.duplicate_headers],
                "high_null_columns": list(self.high_null_columns),
                "type_drift": [drift.to_dict() for drift in self.type_drift],
            },
        }


def _round_rate(value: float) -> float:
    return round(value, 6)


def profile_csv(
    text: str,
    *,
    delimiter: str = ",",
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> CsvProfile:
    """Profile CSV ``text`` and return a :class:`CsvProfile`.

    Empty input (or input with only blank lines) yields no columns and no rows.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if not 0.0 <= high_null_threshold <= 1.0:
        raise ValueError("high_null_threshold must be between 0 and 1")

    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, strict=False)

    header: list[str] | None = None
    # Each data row: (line, fields)
    data_rows: list[tuple[int, list[str]]] = []
    while True:
        before = reader.line_num
        try:
            fields = next(reader)
        except StopIteration:
            break
        if not fields:  # blank line
            continue
        start = before + 1
        if header is None:
            header = fields
        else:
            data_rows.append((start, fields))

    if header is None:
        return CsvProfile(0, (), (), (), (), ())

    width = len(header)
    ragged: list[RaggedRow] = []
    for line, fields in data_rows:
        if len(fields) != width:
            ragged.append(RaggedRow(line=line, expected=width, actual=len(fields)))

    # Per-column cell classification.  Cells absent from short rows are null.
    cells: list[list[tuple[int, str]]] = [[] for _ in range(width)]
    for line, fields in data_rows:
        for index in range(width):
            raw = fields[index] if index < len(fields) else ""
            cells[index].append((line, raw.strip()))

    columns: list[ColumnProfile] = []
    drift: list[TypeDrift] = []
    high_null: list[str] = []
    total = len(data_rows)

    for index, name in enumerate(header):
        non_null = [(line, value) for line, value in cells[index] if value != ""]
        kinds = {line: classify_value(value) for line, value in non_null}
        column_type = _decide_type(Counter(kinds.values()))

        conforming: list[tuple[str, str]] = []  # (kind, value) of conforming cells
        for line, value in non_null:
            kind = kinds[line]
            if column_type == "float" and kind == "int":
                kind = "float"
            if kind == column_type:
                conforming.append((kind, value))
            else:
                drift.append(
                    TypeDrift(
                        line=line,
                        index=index,
                        name=name,
                        expected=column_type or "string",
                        actual=kinds[line],
                    )
                )

        minimum: Any = None
        maximum: Any = None
        if conforming and column_type in ("int", "float"):
            numbers = [float(v) if column_type == "float" else int(v) for _, v in conforming]
            minimum, maximum = min(numbers), max(numbers)
        elif conforming and column_type in ("iso_date", "string"):
            values = [v for _, v in conforming]
            minimum, maximum = min(values), max(values)

        nulls = total - len(non_null)
        null_rate = _round_rate(nulls / total) if total else 0.0
        if total and null_rate > high_null_threshold:
            high_null.append(name)

        columns.append(
            ColumnProfile(
                index=index,
                name=name,
                inferred_type=column_type,
                non_null=len(non_null),
                nulls=nulls,
                null_rate=null_rate,
                distinct=len({value for _, value in non_null}),
                min=minimum,
                max=maximum,
            )
        )

    # Duplicate headers, in order of first occurrence.
    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header):
        positions.setdefault(name, []).append(index)
    duplicates = tuple(
        DuplicateHeader(name=name, indices=tuple(idx))
        for name, idx in positions.items()
        if len(idx) > 1
    )

    drift.sort(key=lambda d: (d.line, d.index))
    return CsvProfile(
        row_count=total,
        columns=tuple(columns),
        ragged_rows=tuple(ragged),
        duplicate_headers=duplicates,
        high_null_columns=tuple(high_null),
        type_drift=tuple(drift),
    )
