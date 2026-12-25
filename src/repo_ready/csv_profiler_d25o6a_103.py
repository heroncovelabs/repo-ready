"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

Everything is computed from CSV text with the standard library ``csv`` module
only.  The same input always yields the same JSON-serializable report.

Column typing
    Each non-null cell is classified as ``bool`` (``true``/``false``, any case),
    ``int``, ``float`` (finite decimal numbers), ``iso_date`` (``YYYY-MM-DD``
    that is a real calendar date) or ``string``.  A column's type is the most
    common type among its non-null cells.  Ties are broken by the fixed order
    ``int, float, bool, iso_date, string``.  Once a column holds at least one
    float cell, its int cells count as float.

Anomalies
    * ``ragged_row``: a data row whose field count differs from the header.
      Missing trailing cells count as nulls; extra cells are ignored.
    * ``duplicate_header``: a header name that occurs more than once.
    * ``high_null``: a column whose null rate reaches the threshold.
    * ``type_drift``: a non-null cell whose type differs from its column type.

Every row-level anomaly carries the exact 1-based physical line on which the
row starts (quoted fields may span several lines).  Column-level anomalies
(``high_null``) carry ``line: None``; ``duplicate_header`` reports the header
line.
"""

from __future__ import annotations

import csv
import datetime as _dt
import io
import itertools
import math
import re
from collections import Counter
from typing import Any

PROFILER_VERSION = 1

TYPE_INT = "int"
TYPE_FLOAT = "float"
TYPE_BOOL = "bool"
TYPE_ISO_DATE = "iso_date"
TYPE_STRING = "string"

#: Tie-break order for column types (earlier wins).
TYPE_ORDER = (TYPE_INT, TYPE_FLOAT, TYPE_BOOL, TYPE_ISO_DATE, TYPE_STRING)

DEFAULT_HIGH_NULL_THRESHOLD = 0.5

_DELIMITER_CANDIDATES = (",", ";", "\t", "|")
_DETECTION_SAMPLE_ROWS = 100
_INT_RE = re.compile(r"[+-]?[0-9]+")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


def classify_value(value: str) -> str:
    """Return the type name of one non-null cell (already stripped)."""
    lowered = value.lower()
    if lowered in ("true", "false"):
        return TYPE_BOOL
    if _INT_RE.fullmatch(value):
        return TYPE_INT
    if _FLOAT_RE.fullmatch(value):
        if math.isfinite(float(value)):
            return TYPE_FLOAT
        return TYPE_STRING
    if _DATE_RE.fullmatch(value):
        try:
            _dt.date.fromisoformat(value)
        except ValueError:
            return TYPE_STRING
        return TYPE_ISO_DATE
    return TYPE_STRING


def detect_delimiter(text: str) -> str:
    """Pick the delimiter giving the widest consistent header among candidates.

    Candidates are ``,``, ``;``, tab and ``|``.  The score is the number of
    sampled rows matching the header width, then the header width.  Ties go to
    the earlier candidate, and ``,`` is the fallback.
    """
    best = ","
    best_key: tuple[int, int] | None = None
    for candidate in _DELIMITER_CANDIDATES:
        try:
            rows = list(
                itertools.islice(
                    (
                        row
                        for row in csv.reader(io.StringIO(text, newline=""), delimiter=candidate)
                        if row
                    ),
                    _DETECTION_SAMPLE_ROWS,
                )
            )
        except csv.Error:
            continue
        if not rows or len(rows[0]) < 2:
            continue
        width = len(rows[0])
        key = (sum(1 for row in rows if len(row) == width), width)
        if best_key is None or key > best_key:
            best, best_key = candidate, key
    return best


def _read_rows(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank row, 1-based lines."""
    rows: list[tuple[int, list[str]]] = []
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, strict=True)
    consumed = 0
    try:
        for fields in reader:
            start = consumed + 1
            consumed = reader.line_num
            if fields:
                rows.append((start, fields))
    except csv.Error as exc:
        raise ValueError(f"malformed CSV near line {reader.line_num + 1}: {exc}") from exc
    return rows


def _validate_threshold(threshold: float) -> None:
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise TypeError("high_null_threshold must be a number")
    if not 0.0 <= threshold <= 1.0 or math.isnan(threshold):
        raise ValueError("high_null_threshold must be between 0 and 1")


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report.

    ``delimiter`` defaults to automatic detection (see :func:`detect_delimiter`).
    The report holds ``dialect``, ``row_count``, ``column_count``, ``columns``
    (in header order) and ``anomalies`` (sorted by line, then column index,
    then kind).  Empty input gives zero columns and zero rows.  Raises
    ``ValueError`` for malformed CSV or an out-of-range threshold.
    """
    _validate_threshold(high_null_threshold)
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if delimiter is None:
        delimiter = detect_delimiter(text)
    if len(delimiter) != 1 or delimiter in ("\r", "\n", '"'):
        raise ValueError("delimiter must be a single printable character")

    parsed = _read_rows(text, delimiter)
    dialect = {"delimiter": delimiter, "quotechar": '"'}
    if not parsed:
        return {
            "version": PROFILER_VERSION,
            "dialect": dialect,
            "row_count": 0,
            "column_count": 0,
            "columns": [],
            "anomalies": [],
        }

    header_line, header_fields = parsed[0]
    names = [name.strip() for name in header_fields]
    width = len(names)
    data = parsed[1:]
    row_count = len(data)

    anomalies: list[dict[str, Any]] = []

    name_positions: dict[str, list[int]] = {}
    for index, name in enumerate(names):
        name_positions.setdefault(name, []).append(index)
    for name, positions in name_positions.items():
        if len(positions) > 1:
            anomalies.append(
                {
                    "kind": "duplicate_header",
                    "line": header_line,
                    "column": name,
                    "column_index": positions[0],
                    "detail": {"occurrences": len(positions), "indexes": positions},
                }
            )

    # Cells per column: (line, stripped value or None when null).
    cells: list[list[tuple[int, str | None]]] = [[] for _ in range(width)]
    for line, fields in data:
        if len(fields) != width:
            anomalies.append(
                {
                    "kind": "ragged_row",
                    "line": line,
                    "column": None,
                    "column_index": None,
                    "detail": {"expected": width, "actual": len(fields)},
                }
            )
        for index in range(width):
            if index < len(fields):
                value = fields[index].strip()
                cells[index].append((line, value if value else None))
            else:
                cells[index].append((line, None))

    columns: list[dict[str, Any]] = []
    for index in range(width):
        column = _profile_column(index, names[index], cells[index], row_count, high_null_threshold)
        columns.append(column["report"])
        anomalies.extend(column["anomalies"])

    anomalies.sort(
        key=lambda item: (
            item["line"] if item["line"] is not None else 0,
            item["column_index"] if item["column_index"] is not None else -1,
            item["kind"],
        )
    )
    return {
        "version": PROFILER_VERSION,
        "dialect": dialect,
        "row_count": row_count,
        "column_count": width,
        "columns": columns,
        "anomalies": anomalies,
    }


def _profile_column(
    index: int,
    name: str,
    cells: list[tuple[int, str | None]],
    row_count: int,
    threshold: float,
) -> dict[str, Any]:
    non_null = [(line, value) for line, value in cells if value is not None]
    null_count = len(cells) - len(non_null)
    null_rate = (null_count / row_count) if row_count else 0.0

    raw_types = [(line, value, classify_value(value)) for line, value in non_null]
    counts: Counter[str] = Counter(kind for _, _, kind in raw_types)
    has_float = counts.get(TYPE_FLOAT, 0) > 0
    if has_float and counts.get(TYPE_INT, 0):
        counts[TYPE_FLOAT] += counts.pop(TYPE_INT)

    if counts:
        dominant = max(
            counts,
            key=lambda kind: (counts[kind], -TYPE_ORDER.index(kind)),
        )
    else:
        dominant = TYPE_STRING

    anomalies: list[dict[str, Any]] = []
    typed: list[tuple[str, str]] = []
    for line, value, kind in raw_types:
        effective = TYPE_FLOAT if (kind == TYPE_INT and has_float) else kind
        if effective != dominant:
            anomalies.append(
                {
                    "kind": "type_drift",
                    "line": line,
                    "column": name,
                    "column_index": index,
                    "detail": {"value_type": effective, "column_type": dominant},
                }
            )
        else:
            typed.append((value, effective))

    distinct_count = len({value for _, value in non_null})
    minimum, maximum = _bounds(typed, dominant)

    high_null = row_count > 0 and null_rate >= threshold
    if high_null:
        anomalies.append(
            {
                "kind": "high_null",
                "line": None,
                "column": name,
                "column_index": index,
                "detail": {"null_rate": null_rate, "threshold": threshold},
            }
        )

    report = {
        "index": index,
        "name": name,
        "inferred_type": dominant,
        "null_count": null_count,
        "null_rate": null_rate,
        "distinct_count": distinct_count,
        "min": minimum,
        "max": maximum,
        "type_counts": {kind: counts[kind] for kind in TYPE_ORDER if kind in counts},
        "drift_count": sum(1 for item in anomalies if item["kind"] == "type_drift"),
        "high_null": high_null,
    }
    return {"report": report, "anomalies": anomalies}


def _bounds(typed: list[tuple[str, str]], kind: str) -> tuple[Any, Any]:
    """Min/max over the cells that match the column type (None when undefined)."""
    if not typed or kind == TYPE_BOOL:
        return None, None
    if kind == TYPE_INT:
        numbers = [int(value) for value, _ in typed]
        return min(numbers), max(numbers)
    if kind == TYPE_FLOAT:
        numbers = [float(value) for value, _ in typed]
        return min(numbers), max(numbers)
    values = [value for value, _ in typed]
    # ISO dates and strings both compare correctly as text.
    return min(values), max(values)
