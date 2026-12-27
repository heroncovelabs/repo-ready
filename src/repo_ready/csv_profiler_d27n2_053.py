"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

The input is CSV text parsed with the stdlib :mod:`csv` module only.  The
first non-blank record is the header; every later non-blank record is a data
row.  Blank lines are skipped.  All line numbers are exact 1-based physical
line numbers of the record start.

Per column the profiler reports the inferred type (``int``, ``float``,
``bool``, ``iso_date`` or ``string``), null count and rate, distinct non-null
values and min/max bounds.  A cell is *null* when it is empty after stripping
whitespace, or when a short row does not have that cell at all.

The column type is the most common type among its non-null cells.  Once a
column holds a float, its int cells count as float.  Ties are broken in the
order ``string``, ``float``, ``iso_date``, ``int``, ``bool`` (most general
first).  A non-null cell whose type differs from the column type is type drift.

Anomalies reported: ragged rows (length differs from the header), duplicate
header names, high-null columns (null rate at or above a threshold), and
type-drift cells.  Output is a plain dict of JSON-serializable values whose
ordering depends only on the input text.
"""

from __future__ import annotations

import csv
import io
import math
import re
from collections import Counter
from collections.abc import Sequence
from datetime import date
from typing import Any

DEFAULT_HIGH_NULL_THRESHOLD = 0.5
CANDIDATE_DELIMITERS = (",", ";", "\t", "|")
COLUMN_TYPES = ("int", "float", "bool", "iso_date", "string")
# Tie-break order for the column type: most general first.
_TIE_ORDER = ("string", "float", "iso_date", "int", "bool")

_INT_RE = re.compile(r"[+-]?[0-9]+")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+\.[0-9]*|\.[0-9]+|[0-9]+)(?:[eE][+-]?[0-9]+)?")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


def _classify(value: str) -> tuple[str, Any]:
    """Return ``(type, python_value)`` for a stripped non-empty cell."""
    if _INT_RE.fullmatch(value):
        try:
            return "int", int(value)
        except ValueError:  # exceeds the int digit limit; treat as text
            return "string", value
    if _FLOAT_RE.fullmatch(value):
        number = float(value)
        if math.isfinite(number):
            return "float", number
        return "string", value
    lowered = value.lower()
    if lowered in ("true", "false"):
        return "bool", lowered == "true"
    if _DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string", value
        return "iso_date", value
    return "string", value


def _records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Parse ``text`` into ``(start_line, fields)`` for each non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records: list[tuple[int, list[str]]] = []
    consumed = 0
    try:
        for fields in reader:
            start = consumed + 1
            consumed = reader.line_num
            if fields:
                records.append((start, fields))
    except csv.Error as exc:
        raise ValueError(f"malformed CSV at line {consumed + 1}") from exc
    return records


def _detect_delimiter(text: str) -> str:
    """Pick the candidate delimiter giving the widest first record.

    Ties go to the earlier candidate; if no candidate splits the first record,
    a comma is used.
    """
    best, best_width = ",", 1
    for candidate in CANDIDATE_DELIMITERS:
        try:
            first = next(
                (r for r in csv.reader(io.StringIO(text, newline=""), delimiter=candidate) if r),
                [],
            )
        except csv.Error:
            continue
        if len(first) > best_width:
            best, best_width = candidate, len(first)
    return best


def _column_type(types: Sequence[str]) -> str:
    """Return the dominant type of a column given its non-null cell types."""
    if not types:
        return "string"
    counts = Counter(types)
    if counts.get("float"):
        # int counts as float once the column holds a float.
        counts["float"] += counts.pop("int", 0)
    best_type, best_count = "string", -1
    for candidate in _TIE_ORDER:
        if counts.get(candidate, 0) > best_count:
            best_type, best_count = candidate, counts[candidate]
    return best_type


def _effective(cell_type: str, dominant: str) -> bool:
    """True when a cell of ``cell_type`` conforms to the column ``dominant`` type."""
    if cell_type == dominant:
        return True
    return dominant == "float" and cell_type == "int"


def _bounds(dominant: str, values: list[Any]) -> tuple[Any, Any]:
    if not values or dominant == "bool":
        return None, None
    if dominant == "float":
        numbers = [float(v) for v in values]
        return min(numbers), max(numbers)
    # int values compare numerically; iso_date and string values compare
    # lexicographically (ISO dates sort chronologically).
    return min(values), max(values)


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a JSON-serializable report.

    ``delimiter`` defaults to automatic detection among ``, ; | <tab>``.
    ``high_null_threshold`` (0..1) flags columns whose null rate is at or above it.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if delimiter is None:
        delimiter = _detect_delimiter(text)
    elif not isinstance(delimiter, str) or len(delimiter) != 1:
        raise ValueError("delimiter must be a single character")
    if not isinstance(high_null_threshold, (int, float)) or not (
        0.0 <= high_null_threshold <= 1.0
    ):
        raise ValueError("high_null_threshold must be between 0 and 1")

    dialect = {"delimiter": delimiter, "quotechar": '"'}
    records = _records(text, delimiter)
    if not records:
        return {
            "dialect": dialect,
            "header_line": None,
            "row_count": 0,
            "columns": [],
            "ragged_rows": [],
            "duplicate_headers": [],
            "high_null_columns": [],
            "type_drift": [],
        }

    header_line, raw_header = records[0]
    names = [name.strip() for name in raw_header]
    width = len(names)
    rows = records[1:]
    row_count = len(rows)

    ragged_rows = [
        {"line": line, "expected": width, "actual": len(fields)}
        for line, fields in rows
        if len(fields) != width
    ]

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(names, start=1):
        positions.setdefault(name, []).append(index)
    duplicate_headers = [
        {"name": name, "line": header_line, "positions": pos}
        for name, pos in positions.items()
        if len(pos) > 1
    ]
    duplicate_headers.sort(key=lambda d: d["positions"][0])

    columns: list[dict[str, Any]] = []
    drift: list[dict[str, Any]] = []
    for col in range(width):
        empty_lines: list[int] = []
        cells: list[tuple[int, str, str, Any]] = []  # (line, stripped, type, value)
        for line, fields in rows:
            if col >= len(fields) or not fields[col].strip():
                empty_lines.append(line)
                continue
            stripped = fields[col].strip()
            cell_type, value = _classify(stripped)
            cells.append((line, stripped, cell_type, value))

        dominant = _column_type([c[2] for c in cells])
        conforming = [c for c in cells if _effective(c[2], dominant)]
        drift_cells = [c for c in cells if not _effective(c[2], dominant)]
        drift_lines = []
        for line, _stripped, cell_type, _value in drift_cells:
            drift_lines.append(line)
            drift.append(
                {
                    "line": line,
                    "column": names[col],
                    "index": col + 1,
                    "expected_type": dominant,
                    "found_type": cell_type,
                }
            )

        conforming_values = [c[3] for c in conforming]
        if dominant == "float":
            conforming_values = [float(v) for v in conforming_values]
        low, high = _bounds(dominant, conforming_values)
        null_count = len(empty_lines)
        columns.append(
            {
                "index": col + 1,
                "name": names[col],
                "header_line": header_line,
                "type": dominant,
                "null_count": null_count,
                "null_rate": null_count / row_count if row_count else 0.0,
                "distinct_count": len({c[1] for c in cells}),
                "min": low,
                "max": high,
                "empty_lines": empty_lines,
                "drift_lines": drift_lines,
            }
        )

    high_null_columns = [
        {"name": c["name"], "index": c["index"], "null_rate": c["null_rate"]}
        for c in columns
        if row_count and c["null_rate"] >= high_null_threshold
    ]

    return {
        "dialect": dialect,
        "header_line": header_line,
        "row_count": row_count,
        "columns": columns,
        "ragged_rows": ragged_rows,
        "duplicate_headers": duplicate_headers,
        "high_null_columns": high_null_columns,
        "type_drift": drift,
    }
