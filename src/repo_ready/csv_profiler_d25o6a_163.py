"""Deterministic CSV schema profiling and data-quality anomaly detection.

``profile_csv`` parses CSV text with the stdlib ``csv`` module only and returns
a JSON-serializable report:

* ``columns`` - one entry per header column, in header order, with the inferred
  ``type`` (``int``, ``float``, ``bool``, ``iso_date`` or ``string``), null
  count/rate, distinct count and min/max bounds of the conforming values.
* ``anomalies`` - ragged rows, duplicate header names, high-null columns and
  type-drift cells, each carrying exact 1-based physical line numbers.

Type inference: every non-null cell is classified on its own.  The column type
is the most common cell type; when a column holds any float, int cells count as
float.  Ties between types resolve to ``string`` (the most general type), then
to the earlier entry in ``_TYPE_ORDER``.  Every other non-null cell of the
column is type drift and is reported with its line.  No minimum share of
matching cells or minimum row count is required.

Null cells are empty or whitespace-only.  Ragged rows (field count differs from
the header) are reported and excluded from column statistics.  Blank lines are
skipped.  Output contains no input cell values in anomaly records, so only
structure and line numbers are echoed.
"""

from __future__ import annotations

import csv
import io
import math
import re
from collections import Counter
from datetime import date
from typing import Any

DEFAULT_HIGH_NULL_THRESHOLD = 0.5

# Fixed priority used only to break ties deterministically among non-string types.
_TYPE_ORDER = ("int", "float", "bool", "iso_date", "string")

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _classify(value: str) -> str:
    """Return the type name of a stripped, non-empty cell value."""
    lowered = value.lower()
    if lowered in ("true", "false"):
        return "bool"
    if _INT_RE.fullmatch(value):
        return "int"
    if _DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    if _FLOAT_RE.fullmatch(value) and math.isfinite(float(value)):
        return "float"
    return "string"


def _to_typed(value: str, cell_type: str) -> Any:
    if cell_type == "int":
        return int(value)
    if cell_type == "float":
        return float(value)
    if cell_type == "bool":
        return value.lower() == "true"
    return value  # iso_date and string bounds compare lexically / chronologically


def _resolve_type(counts: Counter) -> str:
    """Pick the dominant type; int merges into float once a float is present."""
    merged = Counter({k: v for k, v in counts.items() if v})
    if merged.get("float"):
        merged["float"] += merged.pop("int", 0)
    if not merged:
        return "string"
    best = max(merged.values())
    tied = [t for t, n in merged.items() if n == best]
    if "string" in tied:
        return "string"
    return min(tied, key=_TYPE_ORDER.index)


def _conforms(cell_type: str, resolved: str) -> bool:
    if resolved == "float":
        return cell_type in ("int", "float")
    return cell_type == resolved


def _validate_threshold(threshold: float) -> float:
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise TypeError("high_null_threshold must be a number")
    if not (0.0 <= threshold <= 1.0) or math.isnan(threshold):
        raise ValueError("high_null_threshold must be between 0 and 1")
    return float(threshold)


def profile_csv(
    text: str,
    *,
    delimiter: str = ",",
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` whose first record is the header.

    Returns a dict with keys ``delimiter``, ``header``, ``row_count``,
    ``columns`` and ``anomalies``.  Empty input yields an empty header, no
    columns and no anomalies.
    """
    threshold = _validate_threshold(high_null_threshold)
    if not isinstance(delimiter, str) or len(delimiter) != 1:
        raise ValueError("delimiter must be a single character")

    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records: list[tuple[int, list[str]]] = []
    prev_line = 0
    try:
        for row in reader:
            start = prev_line + 1
            prev_line = reader.line_num
            if row:  # skip blank lines
                records.append((start, row))
    except csv.Error as exc:
        raise ValueError(f"malformed CSV near line {reader.line_num + 1}: {exc}") from exc

    if not records:
        return {
            "delimiter": delimiter,
            "header": [],
            "row_count": 0,
            "columns": [],
            "anomalies": {
                "ragged_rows": [],
                "duplicate_headers": [],
                "high_null_columns": [],
                "type_drift": [],
            },
        }

    _, header = records[0]
    width = len(header)
    data = records[1:]

    ragged: list[dict[str, Any]] = []
    good_rows: list[tuple[int, list[str]]] = []
    for line, row in data:
        if len(row) != width:
            ragged.append({"line": line, "expected_fields": width, "actual_fields": len(row)})
        else:
            good_rows.append((line, row))

    # Duplicate header names
    positions: dict[str, list[int]] = {}
    for idx, name in enumerate(header, start=1):
        positions.setdefault(name, []).append(idx)
    duplicate_headers = [
        {"name": name, "columns": cols}
        for name, cols in positions.items()
        if len(cols) > 1
    ]

    columns: list[dict[str, Any]] = []
    drift: list[dict[str, Any]] = []
    high_null: list[dict[str, Any]] = []
    n_rows = len(good_rows)

    for col_idx, name in enumerate(header):
        cells = [(line, row[col_idx].strip()) for line, row in good_rows]
        non_null = [(line, v, _classify(v)) for line, v in cells if v != ""]
        null_count = len(cells) - len(non_null)
        counts = Counter(t for _, _, t in non_null)
        resolved = _resolve_type(counts)

        conforming = []
        column_drift = []
        for line, v, t in non_null:
            if _conforms(t, resolved):
                conforming.append((v, t))
            else:
                column_drift.append({"line": line, "column": name, "observed_type": t, "expected_type": resolved})

        min_v: Any = None
        max_v: Any = None
        if conforming and resolved != "bool":
            typed = [_to_typed(v, resolved) for v, _ in conforming]
            min_v, max_v = min(typed), max(typed)

        null_rate = round(null_count / n_rows, 6) if n_rows else 0.0
        if n_rows and null_rate > threshold:
            high_null.append({"column": name, "index": col_idx + 1, "null_rate": null_rate})

        drift.extend(column_drift)
        columns.append(
            {
                "index": col_idx + 1,
                "name": name,
                "type": resolved,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({v for _, v, _ in non_null}),
                "min": min_v,
                "max": max_v,
                "drift_count": len(column_drift),
            }
        )

    return {
        "delimiter": delimiter,
        "header": list(header),
        "row_count": len(data),
        "columns": columns,
        "anomalies": {
            "ragged_rows": ragged,
            "duplicate_headers": duplicate_headers,
            "high_null_columns": high_null,
            "type_drift": drift,
        },
    }
