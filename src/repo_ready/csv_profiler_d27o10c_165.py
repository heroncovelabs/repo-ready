"""Profile CSV text: column types, null rates, bounds and data-quality anomalies.

``profile_csv(text)`` parses CSV text with the stdlib :mod:`csv` module only and
returns a JSON-serializable report.  Nothing is read from disk and the result
depends only on the arguments, so repeated calls give identical output.

Conventions
-----------
* Blank lines (no characters at all) are skipped.  The first remaining record
  is the header; every later record is a data row.
* Line numbers are 1-based physical line numbers of the first line of a record
  (a quoted field spanning several lines keeps the line where it starts).
* A cell is *null* when it is empty or whitespace only.  A data row shorter than
  the header contributes null cells for its missing columns.  Cells beyond the
  header width are ignored by the column profiles and reported as ragged.
* Non-null cells are classified (after stripping surrounding whitespace) as
  ``bool`` (``true``/``false``, any case), ``int`` (optionally signed decimal
  digits), ``float`` (finite decimal number, e.g. ``1.5`` or ``2e3``),
  ``iso_date`` (``YYYY-MM-DD`` naming a real calendar date) or ``string``.
* A column's type is the most common type among its non-null cells, where
  ``int`` counts as ``float`` once the column holds at least one ``float``.
  If two or more types tie for the most common, the column is ``string``, the
  catch-all type that accepts every value.  A column with no non-null cells is
  ``string`` too.
* Every non-null cell whose type differs from a non-``string`` column type is
  *type drift* and is reported with its line.  ``string`` columns have no drift.
* A column is *high-null* when its null rate is at least the configured
  threshold (default ``0.5``).  Null rate is ``nulls / data rows``.
"""

from __future__ import annotations

import csv
import datetime as _dt
import io
import math
import re
from collections import Counter
from typing import Any

__all__ = ["profile_csv"]

DEFAULT_HIGH_NULL_THRESHOLD = 0.5

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")

_TYPE_NAMES = ("bool", "int", "float", "iso_date", "string")


def _classify(value: str) -> str:
    """Return the type name of one stripped, non-null cell value."""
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


def _decide_column_type(type_counts: Counter) -> str:
    """Pick the column type from per-cell type counts (see module docstring)."""
    counts = Counter({name: type_counts.get(name, 0) for name in _TYPE_NAMES})
    if counts["float"] > 0:
        counts["float"] += counts["int"]
        counts["int"] = 0
    present = {name: n for name, n in counts.items() if n > 0}
    if not present:
        return "string"
    top = max(present.values())
    winners = sorted(name for name, n in present.items() if n == top)
    if len(winners) != 1:
        return "string"
    return winners[0]


def _bounds(column_type: str, values: list[str]) -> tuple[Any, Any]:
    """Min and max over the cells that conform to ``column_type``."""
    if column_type == "bool":
        return None, None
    if column_type == "int":
        nums = [int(v) for v in values if _classify(v) == "int"]
    elif column_type == "float":
        nums = [float(v) for v in values if _classify(v) in ("int", "float")]
    else:
        nums = None
    if nums is not None:
        return (min(nums), max(nums)) if nums else (None, None)
    strings = [v for v in values if column_type == "string" or _classify(v) == column_type]
    return (min(strings), max(strings)) if strings else (None, None)


def profile_csv(
    text: str,
    *,
    delimiter: str = ",",
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report.

    The report holds ``delimiter``, ``header`` (list of names, empty when the
    input has no records), ``row_count`` (data rows), ``columns`` (one dict per
    header column, in column order, with ``index``, ``name``, ``type``,
    ``null_count``, ``null_rate``, ``distinct_count``, ``min`` and ``max``),
    ``high_null_columns``, ``ragged_rows``, ``duplicate_headers`` and
    ``type_drift``.  Every list is ordered deterministically.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if not isinstance(delimiter, str) or len(delimiter) != 1:
        raise ValueError("delimiter must be a single character")
    if not 0.0 <= float(high_null_threshold) <= 1.0:
        raise ValueError("high_null_threshold must be between 0 and 1")

    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    header: list[str] | None = None
    header_line = 0
    data: list[tuple[int, list[str]]] = []  # (start line, cells)
    prev_line = 0
    for row in reader:
        start = prev_line + 1
        prev_line = reader.line_num
        if not row:
            continue  # blank line
        if header is None:
            header = row
            header_line = start
        else:
            data.append((start, row))
    header = header or []
    width = len(header)

    duplicate_headers = []
    seen: dict[str, list[int]] = {}
    for idx, name in enumerate(header):
        seen.setdefault(name, []).append(idx)
    for name in sorted(seen):
        indexes = seen[name]
        if len(indexes) > 1:
            duplicate_headers.append(
                {"name": name, "indexes": indexes, "line": header_line}
            )

    ragged_rows = []
    type_drift_raw: list[tuple[int, int, str, str]] = []  # line, idx, value, type
    columns_values: list[list[str]] = [[] for _ in range(width)]
    columns_types: list[Counter] = [Counter() for _ in range(width)]
    null_counts = [0] * width
    for line, row in data:
        if len(row) != width:
            ragged_rows.append({"line": line, "expected": width, "actual": len(row)})
        for idx in range(width):
            raw = row[idx] if idx < len(row) else ""
            value = raw.strip()
            if value == "":
                null_counts[idx] += 1
                continue
            kind = _classify(value)
            columns_values[idx].append(value)
            columns_types[idx][kind] += 1
            type_drift_raw.append((line, idx, value, kind))

    row_count = len(data)
    columns: list[dict[str, Any]] = []
    column_types: list[str] = []
    for idx in range(width):
        column_type = _decide_column_type(columns_types[idx])
        column_types.append(column_type)
        values = columns_values[idx]
        low, high = _bounds(column_type, values)
        columns.append(
            {
                "index": idx,
                "name": header[idx],
                "type": column_type,
                "null_count": null_counts[idx],
                "null_rate": (null_counts[idx] / row_count) if row_count else 0.0,
                "distinct_count": len(set(values)),
                "min": low,
                "max": high,
            }
        )

    high_null_columns = [
        {"index": c["index"], "name": c["name"], "null_rate": c["null_rate"]}
        for c in columns
        if row_count and c["null_rate"] >= float(high_null_threshold)
    ]

    type_drift = []
    for line, idx, value, kind in type_drift_raw:
        expected = column_types[idx]
        if expected == "string" or kind == expected:
            continue
        if expected == "float" and kind == "int":
            continue
        type_drift.append(
            {
                "line": line,
                "index": idx,
                "name": header[idx],
                "value": value,
                "found_type": kind,
                "expected_type": expected,
            }
        )
    type_drift.sort(key=lambda d: (d["line"], d["index"]))

    return {
        "delimiter": delimiter,
        "header": list(header),
        "row_count": row_count,
        "columns": columns,
        "high_null_columns": high_null_columns,
        "ragged_rows": ragged_rows,
        "duplicate_headers": duplicate_headers,
        "type_drift": type_drift,
    }
