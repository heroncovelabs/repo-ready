"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

Stdlib ``csv`` only. Input is CSV text; output is a plain JSON-serializable dict.

Column type rules
-----------------
* Each non-null cell is classified as ``bool`` (``true``/``false``, any case),
  ``int``, ``float``, ``iso_date`` (``YYYY-MM-DD`` that is a real calendar date)
  or ``string``.
* The column type is the most common cell type. Once the column holds a float,
  int cells count as float. Ties go to the type seen first in the column.
* Every other non-null cell is type drift and is reported with its 1-based line.

Null cells are empty or whitespace-only cells. Cells missing from a short
(ragged) row count as null. Extra cells in a long row are ignored for profiling.
"""

from __future__ import annotations

import csv
import datetime as _dt
import io
import json
import re
from collections import Counter
from typing import Any

__all__ = ["DEFAULT_HIGH_NULL_THRESHOLD", "profile_csv", "to_json"]

DEFAULT_HIGH_NULL_THRESHOLD = 0.5
CANDIDATE_DELIMITERS = (",", ";", "\t", "|")
SNIFF_LINE_LIMIT = 50

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(\d+\.\d*|\.\d+|\d+)([eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _classify(value: str) -> str:
    """Return the type name of a non-null, stripped cell value."""
    lowered = value.lower()
    if lowered in ("true", "false"):
        return "bool"
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value):
        return "float"
    if _DATE_RE.fullmatch(value):
        try:
            _dt.date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _sniff_delimiter(text: str) -> str:
    """Pick the candidate delimiter giving the widest header row (ties: candidate order)."""
    lines = [line for line in text.splitlines() if line.strip()][:SNIFF_LINE_LIMIT]
    if not lines:
        return ","
    best, best_width = ",", 0
    for candidate in CANDIDATE_DELIMITERS:
        header = next(csv.reader([lines[0]], delimiter=candidate, quotechar='"'), [])
        width = len(header)
        if width > best_width:
            best, best_width = candidate, width
    return best


def _read_rows(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, row)`` for every non-blank CSV record (1-based lines)."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, quotechar='"')
    records: list[tuple[int, list[str]]] = []
    previous_line = 0
    for row in reader:
        start_line = previous_line + 1
        previous_line = reader.line_num
        if not row or (len(row) == 1 and not row[0].strip()):  # blank or whitespace-only line
            continue
        records.append((start_line, row))
    return records


def _column_type(cell_types: list[str]) -> str:
    """Resolve the dominant type of a column from its non-null cell types."""
    if not cell_types:
        return "string"
    counts: Counter[str] = Counter(cell_types)
    if "float" in counts:
        counts["float"] += counts.pop("int", 0)
    first_seen: dict[str, int] = {}
    for index, kind in enumerate(cell_types):
        first_seen.setdefault(kind, index)
    if "float" in first_seen and "int" in first_seen:
        first_seen["float"] = min(first_seen["float"], first_seen["int"])
    return max(counts, key=lambda kind: (counts[kind], -first_seen[kind]))


def _bounds(dominant: str, values: list[str]) -> tuple[Any, Any]:
    """Min/max of the non-drift values, in JSON-friendly form."""
    if not values or dominant == "bool":
        return None, None
    if dominant in ("int", "float"):
        numbers = [float(v) if dominant == "float" else int(v) for v in values]
        return min(numbers), max(numbers)
    # iso_date strings sort chronologically; string sorts lexicographically.
    return min(values), max(values)


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report.

    The first non-blank record is the header. ``delimiter`` is sniffed when not
    given. A column is high-null when its null rate is strictly greater than
    ``high_null_threshold``.
    """
    if not 0.0 <= high_null_threshold <= 1.0:
        raise ValueError("high_null_threshold must be between 0 and 1")
    chosen = delimiter if delimiter is not None else _sniff_delimiter(text)
    if len(chosen) != 1:
        raise ValueError("delimiter must be a single character")

    records = _read_rows(text, chosen)
    dialect = {"delimiter": chosen, "quotechar": '"'}
    if not records:
        return {
            "dialect": dialect,
            "row_count": 0,
            "column_count": 0,
            "columns": [],
            "ragged_rows": [],
            "duplicate_headers": [],
            "high_null_columns": [],
            "type_drift": [],
        }

    _, header = records[0]
    data = records[1:]
    width = len(header)

    ragged_rows = []
    for line, row in data:
        if len(row) != width:
            ragged_rows.append({"line": line, "expected": width, "actual": len(row)})

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header):
        positions.setdefault(name, []).append(index + 1)
    first_header_line = records[0][0]
    duplicate_headers = [
        {"name": name, "indices": indices, "line": first_header_line}
        for name, indices in positions.items()
        if len(indices) > 1
    ]

    columns: list[dict[str, Any]] = []
    type_drift: list[dict[str, Any]] = []
    for col, name in enumerate(header):
        cells: list[tuple[int, str]] = []  # (line, stripped value) for non-null cells
        null_count = 0
        for line, row in data:
            raw = row[col] if col < len(row) else ""
            value = raw.strip()
            if value == "":
                null_count += 1
            else:
                cells.append((line, value))

        cell_types = [_classify(value) for _, value in cells]
        dominant = _column_type(cell_types)

        drift_count = 0
        clean_values: list[str] = []
        for (line, value), kind in zip(cells, cell_types):
            # int cells sit inside a float column (see module docstring).
            conforms = kind == dominant or (dominant == "float" and kind == "int")
            if conforms:
                clean_values.append(value)
            else:
                drift_count += 1
                type_drift.append(
                    {
                        "line": line,
                        "column": name,
                        "index": col + 1,
                        "value": value,
                        "expected_type": dominant,
                        "actual_type": kind,
                    }
                )

        row_count = len(data)
        low, high = _bounds(dominant, clean_values)
        columns.append(
            {
                "index": col + 1,
                "name": name,
                "type": dominant,
                "null_count": null_count,
                "null_rate": round(null_count / row_count, 6) if row_count else 0.0,
                "distinct_count": len({value for _, value in cells}),
                "min": low,
                "max": high,
                "drift_count": drift_count,
                "high_null": bool(row_count) and null_count / row_count > high_null_threshold,
            }
        )

    high_null_columns = [c["name"] for c in columns if c["high_null"]]
    return {
        "dialect": dialect,
        "row_count": len(data),
        "column_count": width,
        "columns": columns,
        "ragged_rows": ragged_rows,
        "duplicate_headers": duplicate_headers,
        "high_null_columns": high_null_columns,
        "type_drift": type_drift,
    }


def to_json(report: dict[str, Any]) -> str:
    """Serialize a report deterministically."""
    return json.dumps(report, sort_keys=True, indent=2)
