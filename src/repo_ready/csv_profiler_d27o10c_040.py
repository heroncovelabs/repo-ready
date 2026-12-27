"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

:func:`profile_csv` takes CSV *text* and returns a JSON-serializable report:

* ``delimiter`` - the dialect delimiter, chosen from ``, ; TAB |`` as the
  candidate giving the widest first record (ties keep candidate order;
  default ``,``).
* ``row_count`` - well-formed data rows (blank lines are ignored and the
  header is not counted).
* ``columns`` - one entry per header column, in column order, with
  ``position`` (1-based), ``name``, ``type``, ``null_count``, ``null_rate``,
  ``distinct_count``, ``min`` and ``max``.
* ``ragged_rows`` - records whose field count differs from the header,
  as ``{"line", "expected", "actual"}``.  Ragged rows are counted but kept
  out of column statistics.
* ``duplicate_headers`` - header names used more than once, as
  ``{"name", "positions"}``.
* ``high_null_columns`` - columns whose null rate is strictly above
  ``high_null_threshold``, as ``{"position", "name", "null_rate"}``.
* ``type_drift`` - non-null cells whose type differs from their column's
  dominant type, as ``{"line", "position", "column", "value",
  "expected_type"}``.

Type inference (per non-null cell, after stripping whitespace)::

    int       [+-]?digits
    float     finite decimal/scientific number that is not an int
    bool      true / false (case-insensitive)
    iso_date  YYYY-MM-DD that is a valid calendar date
    string    anything else

A column's dominant type is the most common cell type.  Once a column holds a
float, its int cells count as float.  Ties go to the type seen first.  Every
other non-null cell is drift and is reported with its 1-based physical line
number (for quoted multi-line records, the line where the record starts).
Null means an empty cell after stripping.  A column without any non-null cell
is typed ``string``.

``min``/``max`` cover the cells that match the dominant type: numeric bounds
for ``int``/``float`` (int bounds stay int, otherwise float), lexicographic
bounds for ``iso_date`` (which orders like dates) and ``string``, and ``None``
for ``bool``.

Only the Python standard library is used; output is deterministic.
"""

from __future__ import annotations

import csv
import io
import math
import re
from collections import Counter
from datetime import date
from typing import Any

__all__ = ["DELIMITER_CANDIDATES", "HIGH_NULL_THRESHOLD", "TYPES", "infer_cell_type", "profile_csv"]

TYPES = ("int", "float", "bool", "iso_date", "string")
DELIMITER_CANDIDATES = (",", ";", "\t", "|")
HIGH_NULL_THRESHOLD = 0.5

_INT_RE = re.compile(r"[+-]?[0-9]+")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


def infer_cell_type(value: str) -> str:
    """Return the type name of one cell value (whitespace is stripped first)."""
    v = value.strip()
    if _INT_RE.fullmatch(v):
        return "int"
    if _FLOAT_RE.fullmatch(v) and math.isfinite(float(v)):
        return "float"
    if v.lower() in ("true", "false"):
        return "bool"
    if _DATE_RE.fullmatch(v):
        try:
            date.fromisoformat(v)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _pick_delimiter(text: str) -> str:
    best, best_width = ",", -1
    for candidate in DELIMITER_CANDIDATES:
        first = next(csv.reader(io.StringIO(text, newline=""), delimiter=candidate), [])
        if len(first) > best_width:
            best, best_width = candidate, len(first)
    return best


def _records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    out: list[tuple[int, list[str]]] = []
    while True:
        start = reader.line_num + 1
        try:
            row = next(reader)
        except StopIteration:
            break
        if row:
            out.append((start, row))
    return out


def _dominant_type(types: list[str]) -> str:
    effective = ["float" if t == "int" and "float" in types else t for t in types]
    counts: Counter[str] = Counter(effective)
    best, best_count = "string", -1
    for t in effective:  # first-seen order breaks ties
        if counts[t] > best_count:
            best, best_count = t, counts[t]
    return best


def _bounds(dominant: str, cells: list[tuple[str, str]]) -> tuple[Any, Any]:
    """``cells`` holds ``(cell_type, stripped_value)`` for non-null cells."""
    if dominant == "bool":
        return None, None
    if dominant == "int":
        nums: list[Any] = [int(v) for t, v in cells if t == "int"]
    elif dominant == "float":
        nums = [float(v) for t, v in cells if t in ("int", "float")]
    else:
        nums = []
        values = [v for t, v in cells if t == dominant]
        return (min(values), max(values)) if values else (None, None)
    return (min(nums), max(nums)) if nums else (None, None)


def _profile_column(
    position: int,
    name: str,
    cells: list[tuple[int, str]],
    row_count: int,
    high_null_threshold: float,
) -> tuple[dict[str, Any], list[tuple[int, str, str]]]:
    """Profile one column. ``cells`` holds ``(line, raw_value)`` per well-formed row."""
    stripped = [(line, raw.strip()) for line, raw in cells]
    non_null = [(line, v) for line, v in stripped if v != ""]
    typed = [(line, infer_cell_type(v), v) for line, v in non_null]
    types = [t for _, t, _ in typed]
    dominant = _dominant_type(types) if types else "string"

    drift: list[tuple[int, str, str]] = []
    for line, t, v in typed:
        effective = "float" if t == "int" and dominant == "float" else t
        if effective != dominant:
            drift.append((line, v, dominant))

    null_count = len(stripped) - len(non_null)
    null_rate = round(null_count / row_count, 6) if row_count else 0.0
    bounds_cells = [(t, v) for _, t, v in typed]
    lo, hi = _bounds(dominant, bounds_cells)
    column = {
        "position": position,
        "name": name,
        "type": dominant,
        "null_count": null_count,
        "null_rate": null_rate,
        "distinct_count": len({v for _, v in non_null}),
        "min": lo,
        "max": hi,
        "high_null": null_rate > high_null_threshold,
    }
    return column, drift


def profile_csv(
    text: str,
    *,
    high_null_threshold: float = HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report."""
    if not 0.0 <= high_null_threshold <= 1.0:
        raise ValueError("high_null_threshold must be between 0 and 1")
    if text.startswith("\ufeff"):
        text = text[1:]

    delimiter = _pick_delimiter(text)
    records = _records(text, delimiter)
    if not records:
        return {
            "delimiter": delimiter,
            "row_count": 0,
            "columns": [],
            "ragged_rows": [],
            "duplicate_headers": [],
            "high_null_columns": [],
            "type_drift": [],
        }

    _, header = records[0]
    width = len(header)
    body = records[1:]

    ragged = [
        {"line": line, "expected": width, "actual": len(row)}
        for line, row in body
        if len(row) != width
    ]
    good = [(line, row) for line, row in body if len(row) == width]
    row_count = len(good)

    columns: list[dict[str, Any]] = []
    drift_rows: list[dict[str, Any]] = []
    for idx, name in enumerate(header):
        cells = [(line, row[idx]) for line, row in good]
        column, drift = _profile_column(idx + 1, name, cells, row_count, high_null_threshold)
        columns.append(column)
        for line, value, expected in drift:
            drift_rows.append(
                {
                    "line": line,
                    "position": idx + 1,
                    "column": name,
                    "value": value,
                    "expected_type": expected,
                }
            )

    positions: dict[str, list[int]] = {}
    for idx, name in enumerate(header):
        positions.setdefault(name, []).append(idx + 1)
    duplicates = [
        {"name": name, "positions": pos} for name, pos in positions.items() if len(pos) > 1
    ]

    high_null = [
        {"position": c["position"], "name": c["name"], "null_rate": c["null_rate"]}
        for c in columns
        if c["high_null"]
    ]
    for c in columns:
        del c["high_null"]

    drift_rows.sort(key=lambda d: (d["line"], d["position"]))
    return {
        "delimiter": delimiter,
        "row_count": row_count,
        "columns": columns,
        "ragged_rows": ragged,
        "duplicate_headers": duplicates,
        "high_null_columns": high_null,
        "type_drift": drift_rows,
    }
