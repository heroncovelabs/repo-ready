"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

The profiler reads CSV *text* with the standard :mod:`csv` module only and
returns a JSON-serializable report.  Nothing is sampled, randomized or read
from the clock, so the same input always produces the same report.

Column typing
-------------
Every non-null cell (a cell whose stripped text is non-empty) is classified as
one of ``bool`` (``true``/``false``, case-insensitive), ``int``, ``float``,
``iso_date`` (``YYYY-MM-DD`` naming a real calendar date) or ``string``.

The column type is the most common classification among its non-null cells.
Once a column holds at least one ``float`` cell, its ``int`` cells count as
``float``.  Ties are broken by first occurrence in the column.  Every other
non-null cell is *type drift* and is reported with its 1-based physical line
number, regardless of how short the column is.  There is no minimum share or
row count before drift is reported.

Structure checks
----------------
* ``ragged_rows``: a data record whose field count differs from the header.
  Missing trailing fields count as null cells; extra fields are ignored for
  profiling.  Blank lines are not records and are skipped.
* ``duplicate_headers``: header names that occur more than once, with the
  1-based column indexes where they occur.
* ``high_null_columns``: columns whose null rate is strictly greater than
  ``high_null_threshold`` (default ``0.5``).

Line numbers
------------
Lines are physical lines of the input text.  A record whose quoted field spans
several lines is reported at the line on which it starts.
"""

from __future__ import annotations

import csv
import datetime as _dt
import io
import re
from typing import Any

__all__ = ["profile_csv", "DEFAULT_HIGH_NULL_THRESHOLD"]

DEFAULT_HIGH_NULL_THRESHOLD = 0.5

_INT_RE = re.compile(r"[+-]?[0-9]+\Z")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\Z")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}\Z")
_BOOL_VALUES = {"true": True, "false": False}

# Used only to break ties between equally common types.
_TYPE_ORDER = ("int", "float", "bool", "iso_date", "string")


def _classify(value: str) -> str:
    """Return the raw type of a stripped, non-empty cell."""
    if value.lower() in _BOOL_VALUES:
        return "bool"
    if _INT_RE.match(value):
        return "int"
    if _FLOAT_RE.match(value):
        return "float"
    if _DATE_RE.match(value):
        try:
            _dt.date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _typed(value: str, kind: str) -> Any:
    """Convert a stripped cell of the given effective type for bounds."""
    if kind == "int":
        return int(value)
    if kind == "float":
        return float(value)
    if kind == "bool":
        return _BOOL_VALUES[value.lower()]
    return value  # iso_date (lexicographic == chronological) and string


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank CSV record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, strict=False)
    records: list[tuple[int, list[str]]] = []
    prev_end = 0
    for fields in reader:
        start = prev_end + 1
        prev_end = reader.line_num
        if not fields:
            continue
        records.append((start, fields))
    return records


def _profile_column(
    index: int,
    name: str,
    cells: list[tuple[int, str]],
    row_count: int,
    threshold: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Profile one column.

    ``cells`` holds ``(line, stripped_value)`` for every non-null cell, in
    file order.  Returns the column summary and its type-drift anomalies.
    """
    null_count = row_count - len(cells)
    null_rate = (null_count / row_count) if row_count else 0.0

    raw = [(line, value, _classify(value)) for line, value in cells]
    has_float = any(kind == "float" for _, _, kind in raw)

    def effective(kind: str) -> str:
        return "float" if (has_float and kind == "int") else kind

    counts: dict[str, int] = {}
    first_seen: dict[str, int] = {}
    for position, (_, _, kind) in enumerate(raw):
        eff = effective(kind)
        counts[eff] = counts.get(eff, 0) + 1
        first_seen.setdefault(eff, position)

    if counts:
        column_type = min(
            counts,
            key=lambda t: (-counts[t], first_seen[t]),
        )
    else:
        column_type = "string"

    drift: list[dict[str, Any]] = []
    typed_values: list[Any] = []
    for line, value, kind in raw:
        eff = effective(kind)
        if eff != column_type:
            drift.append(
                {
                    "line": line,
                    "column": name,
                    "column_index": index,
                    "value": value,
                    "expected_type": column_type,
                    "actual_type": eff,
                }
            )
        else:
            typed_values.append(_typed(value, eff))

    distinct = len({value for _, value in cells})
    summary: dict[str, Any] = {
        "index": index,
        "name": name,
        "type": column_type,
        "row_count": row_count,
        "non_null_count": len(cells),
        "null_count": null_count,
        "null_rate": round(null_rate, 6),
        "distinct_count": distinct,
        "min": min(typed_values) if typed_values else None,
        "max": max(typed_values) if typed_values else None,
        "high_null": null_rate > threshold,
        "drift_count": len(drift),
    }
    return summary, drift


def profile_csv(
    text: str,
    *,
    delimiter: str = ",",
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV text and return a deterministic JSON-serializable report.

    The first record is the header.  Empty input (or input holding only blank
    lines) yields an empty profile with no columns.  Columns appear in header
    order.  ``high_null_threshold`` is the null rate above which a column is
    listed in ``high_null_columns``.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if len(delimiter) != 1:
        raise ValueError("delimiter must be a single character")
    if not 0.0 <= high_null_threshold <= 1.0:
        raise ValueError("high_null_threshold must be between 0 and 1")

    records = _read_records(text, delimiter)
    report: dict[str, Any] = {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "row_count": 0,
        "column_count": 0,
        "columns": [],
        "duplicate_headers": [],
        "ragged_rows": [],
        "high_null_columns": [],
        "type_drift": [],
    }
    if not records:
        return report

    _, header = records[0]
    names = [name.strip() for name in header]
    width = len(names)

    seen: dict[str, list[int]] = {}
    for position, name in enumerate(names, start=1):
        seen.setdefault(name, []).append(position)
    report["duplicate_headers"] = [
        {"name": name, "column_indexes": positions}
        for name, positions in seen.items()
        if len(positions) > 1
    ]

    data = records[1:]
    report["row_count"] = len(data)
    report["column_count"] = width

    columns_cells: list[list[tuple[int, str]]] = [[] for _ in range(width)]
    for line, fields in data:
        if len(fields) != width:
            report["ragged_rows"].append(
                {
                    "line": line,
                    "expected_fields": width,
                    "actual_fields": len(fields),
                }
            )
        for idx in range(width):
            value = fields[idx].strip() if idx < len(fields) else ""
            if value:
                columns_cells[idx].append((line, value))

    columns: list[dict[str, Any]] = []
    drift: list[dict[str, Any]] = []
    for idx, name in enumerate(names):
        summary, col_drift = _profile_column(
            idx + 1, name, columns_cells[idx], len(data), high_null_threshold
        )
        columns.append(summary)
        drift.extend(col_drift)

    drift.sort(key=lambda d: (d["line"], d["column_index"]))
    report["columns"] = columns
    report["type_drift"] = drift
    report["high_null_columns"] = [c["name"] for c in columns if c["high_null"]]
    return report
