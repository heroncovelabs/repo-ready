"""Deterministic CSV schema profiler and data-quality anomaly detector.

``profile_csv`` reads CSV text with the standard :mod:`csv` module only and
returns a plain :class:`dict` (JSON-serializable) describing:

- per-column inferred type (``int``, ``float``, ``bool``, ``iso_date`` or
  ``string``), null rate, distinct count and min/max bounds;
- anomalies: ragged rows, duplicate header names, high-null columns and
  type-drift cells, each row-level anomaly carrying its exact 1-based
  physical line number.

Type rules
----------
A non-null cell is classified as ``bool`` (``true``/``false``, any case),
``int`` (optionally signed decimal digits), ``float`` (finite decimal number
with optional fraction and exponent), ``iso_date`` (``YYYY-MM-DD`` that is a
real calendar date) or ``string`` otherwise.

The column type is the most common classification among its non-null cells.
Once a column contains a ``float`` cell, ``int`` cells count as ``float``.
Ties are resolved in favour of the classification that appears first in the
column.  Every other non-null cell is *type drift* and is reported with its
line.  No minimum share of matching cells or minimum row count is required.
"""

from __future__ import annotations

import csv
import datetime as _datetime
import io
import math
import re
from collections import Counter
from typing import Any

__all__ = ["profile_csv"]

_BOM = "\ufeff"
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_BOOL_VALUES = frozenset({"true", "false"})


def _classify(value: str) -> str:
    """Return the type classification of a stripped, non-null cell."""
    lowered = value.lower()
    if lowered in _BOOL_VALUES:
        return "bool"
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value):
        return "float"
    if _DATE_RE.fullmatch(value):
        try:
            _datetime.date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _is_drift(kind: str, column_type: str) -> bool:
    if kind == column_type:
        return False
    # Integers are valid members of a float column.
    return not (column_type == "float" and kind == "int")


def _bounds(values: list[str], column_type: str) -> tuple[Any, Any]:
    """Min/max over cells conforming to ``column_type``; ``(None, None)`` if none."""
    if column_type in ("int", "float"):
        numbers: list[int | float] = []
        for value in values:
            if column_type == "float":
                number: int | float = float(value)
            else:
                number = int(value)
            if math.isfinite(number):
                numbers.append(number)
        if not numbers:
            return None, None
        return min(numbers), max(numbers)
    if column_type == "bool":
        lowered = [v.lower() for v in values]
        return (min(lowered), max(lowered)) if lowered else (None, None)
    if not values:
        return None, None
    return min(values), max(values)


def profile_csv(
    text: str,
    *,
    delimiter: str = ",",
    high_null_threshold: float = 0.5,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic JSON-serializable report.

    The first non-blank record is the header.  Blank physical lines are
    skipped as records but still counted for line numbers.

    Raises :class:`ValueError` for an invalid delimiter or threshold.
    """
    if not isinstance(delimiter, str) or len(delimiter) != 1:
        raise ValueError("delimiter must be a single character")
    if delimiter in ("\r", "\n", '"'):
        raise ValueError("delimiter must not be a newline or quote character")
    if not 0.0 <= high_null_threshold <= 1.0:
        raise ValueError("high_null_threshold must be between 0 and 1")

    if text.startswith(_BOM):
        text = text[len(_BOM):]

    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records: list[tuple[int, list[str]]] = []  # (start line, cells)
    prev_line = 0
    for cells in reader:
        start = prev_line + 1
        prev_line = reader.line_num
        if not cells:  # blank physical line
            continue
        records.append((start, cells))

    anomalies: list[dict[str, Any]] = []
    if not records:
        return {
            "dialect": {"delimiter": delimiter},
            "row_count": 0,
            "column_count": 0,
            "columns": [],
            "anomalies": [],
        }

    header_line, header = records[0]
    names = list(header)
    width = len(names)

    seen: dict[str, list[int]] = {}
    for index, name in enumerate(names):
        seen.setdefault(name, []).append(index)
    for name, indices in seen.items():
        if len(indices) > 1:
            anomalies.append({
                "type": "duplicate_header",
                "line": header_line,
                "name": name,
                "columns": [i + 1 for i in indices],
            })

    data = records[1:]
    row_count = len(data)
    # Column-major cell values; missing cells in ragged rows are nulls.
    column_cells: list[list[str | None]] = [[] for _ in range(width)]
    for line, cells in data:
        if len(cells) != width:
            anomalies.append({
                "type": "ragged_row",
                "line": line,
                "expected": width,
                "actual": len(cells),
            })
        for index in range(width):
            column_cells[index].append(cells[index] if index < len(cells) else None)

    columns: list[dict[str, Any]] = []
    for index, name in enumerate(names):
        raw = column_cells[index]
        stripped = [None if v is None or v.strip() == "" else v.strip() for v in raw]
        non_null = [(i, v) for i, v in enumerate(stripped) if v is not None]
        null_count = row_count - len(non_null)
        null_rate = round(null_count / row_count, 6) if row_count else 0.0

        kinds = [(_classify(v), line_index) for line_index, v in non_null]
        counts: Counter[str] = Counter()
        first_seen: dict[str, int] = {}
        for kind, _ in kinds:
            counts[kind] += 1
            first_seen.setdefault(kind, len(first_seen))
        if counts["float"]:
            counts["float"] += counts.pop("int", 0)
        if counts:
            column_type = max(
                counts,
                key=lambda k: (counts[k], -first_seen.get(k, len(first_seen))),
            )
        else:
            column_type = "string"

        for (line_index, value), (kind, _) in zip(non_null, kinds):
            if _is_drift(kind, column_type):
                anomalies.append({
                    "type": "type_drift",
                    "line": data[line_index][0],
                    "column": name,
                    "column_index": index + 1,
                    "value": value,
                    "expected_type": column_type,
                    "actual_type": kind,
                })

        conforming = [v for i, v in non_null if not _is_drift(_classify(v), column_type)]
        minimum, maximum = _bounds(conforming, column_type)
        if column_type == "float":
            minimum = None if minimum is None else float(minimum)
            maximum = None if maximum is None else float(maximum)
        elif column_type == "int" and minimum is not None:
            minimum, maximum = int(minimum), int(maximum)

        columns.append({
            "index": index + 1,
            "name": name,
            "type": column_type,
            "null_count": null_count,
            "null_rate": null_rate,
            "distinct_count": len({v for _, v in non_null}),
            "min": minimum,
            "max": maximum,
        })

    for column in columns:
        if row_count and column["null_rate"] > high_null_threshold:
            anomalies.append({
                "type": "high_null",
                "column": column["name"],
                "column_index": column["index"],
                "null_rate": column["null_rate"],
                "threshold": high_null_threshold,
            })

    return {
        "dialect": {"delimiter": delimiter},
        "row_count": row_count,
        "column_count": width,
        "columns": columns,
        "anomalies": anomalies,
    }
