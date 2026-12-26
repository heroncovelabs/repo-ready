"""Deterministic CSV schema profiler and data-quality anomaly detector.

``profile_csv`` reads CSV text with the stdlib :mod:`csv` module only and
returns a plain :class:`dict` (JSON-serializable) describing:

- one entry per column, in header order, with its inferred type
  (``int``, ``float``, ``bool``, ``iso_date`` or ``string``), null count and
  rate, distinct count and min/max bounds over conforming values;
- anomalies: ragged rows, duplicate header names, high-null columns and
  type-drift cells, each with an exact 1-based physical line number.

Type inference rules:

- A cell is *null* when it is empty after stripping whitespace, or when a
  short row has no cell for that column.
- A column's type is the most common type among its non-null cells.  Once a
  column holds at least one ``float`` cell, its ``int`` cells count as
  ``float``.  Ties are broken by the type that appears first in the column.
- Every other non-null cell is *type drift* and is reported with its line,
  however short the column is.

Blank lines are skipped.  Cells beyond the header width are ignored for
profiling but the row is reported as ragged.
"""

from __future__ import annotations

import csv
import datetime as _datetime
import io
import re
from collections import Counter
from typing import Any

__all__ = ["profile_csv"]

_BOM = "\ufeff"
_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_BOOL_VALUES = frozenset({"true", "false"})
DEFAULT_HIGH_NULL_THRESHOLD = 0.5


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
            _datetime.date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank CSV record."""
    if text.startswith(_BOM):
        text = text[len(_BOM):]
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records: list[tuple[int, list[str]]] = []
    while True:
        start = reader.line_num + 1
        try:
            fields = next(reader)
        except StopIteration:
            break
        if not fields:
            continue  # blank line
        records.append((start, fields))
    return records


def _profile_column(
    index: int,
    name: str,
    cells: list[tuple[int, str]],
    row_count: int,
    high_null_threshold: float,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any] | None]:
    """Profile one column.

    ``cells`` holds ``(line, raw_value)`` for every data row, where a missing
    cell from a short row is passed as ``""``.  Returns the column summary,
    its type-drift anomalies and an optional high-null anomaly.
    """
    non_null: list[tuple[int, str, str]] = []  # (line, value, raw class)
    for line, raw in cells:
        value = raw.strip()
        if value:
            non_null.append((line, value, _classify(value)))

    null_count = row_count - len(non_null)
    null_rate = round(null_count / row_count, 6) if row_count else 0.0

    has_float = any(cls == "float" for _, _, cls in non_null)

    def effective(cls: str) -> str:
        return "float" if cls == "int" and has_float else cls

    counts: Counter[str] = Counter()
    first_seen: dict[str, int] = {}
    for position, (_, _, cls) in enumerate(non_null):
        eff = effective(cls)
        counts[eff] += 1
        first_seen.setdefault(eff, position)
    if counts:
        dominant = max(counts, key=lambda t: (counts[t], -first_seen[t]))
    else:
        dominant = "string"

    drift: list[dict[str, Any]] = []
    conforming: list[str] = []
    for line, value, cls in non_null:
        if effective(cls) == dominant:
            conforming.append(value)
        else:
            drift.append(
                {
                    "line": line,
                    "column": index,
                    "name": name,
                    "value": value,
                    "expected_type": dominant,
                }
            )

    minimum: Any = None
    maximum: Any = None
    if conforming and dominant in ("int", "float"):
        convert = int if dominant == "int" else float
        numbers = [convert(v) for v in conforming]
        minimum, maximum = min(numbers), max(numbers)
    elif conforming and dominant in ("iso_date", "string"):
        minimum, maximum = min(conforming), max(conforming)

    summary = {
        "index": index,
        "name": name,
        "type": dominant,
        "null_count": null_count,
        "null_rate": null_rate,
        "distinct_count": len({v for _, v, _ in non_null}),
        "min": minimum,
        "max": maximum,
    }

    high_null = None
    if row_count and null_rate >= high_null_threshold:
        high_null = {"index": index, "name": name, "null_rate": null_rate}
    return summary, drift, high_null


def profile_csv(
    text: str,
    *,
    delimiter: str = ",",
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` whose first non-blank record is the header.

    ``high_null_threshold`` is the null rate (inclusive) at or above which a
    column is reported as high-null.  Empty input yields an empty profile.
    """
    records = _read_records(text, delimiter)
    report: dict[str, Any] = {
        "dialect": {"delimiter": delimiter},
        "row_count": 0,
        "columns": [],
        "anomalies": {
            "ragged_rows": [],
            "duplicate_headers": [],
            "high_null_columns": [],
            "type_drift": [],
        },
    }
    if not records:
        return report

    _, header = records[0]
    width = len(header)
    data = records[1:]
    report["row_count"] = len(data)

    seen: dict[str, list[int]] = {}
    for index, name in enumerate(header):
        seen.setdefault(name, []).append(index)
    report["anomalies"]["duplicate_headers"] = [
        {"name": name, "indices": indices}
        for name, indices in seen.items()
        if len(indices) > 1
    ]

    ragged: list[dict[str, Any]] = []
    for line, fields in data:
        if len(fields) != width:
            ragged.append({"line": line, "expected": width, "actual": len(fields)})
    report["anomalies"]["ragged_rows"] = ragged

    drift: list[dict[str, Any]] = []
    high_null: list[dict[str, Any]] = []
    columns: list[dict[str, Any]] = []
    for index, name in enumerate(header):
        cells = [
            (line, fields[index] if index < len(fields) else "")
            for line, fields in data
        ]
        summary, col_drift, col_high_null = _profile_column(
            index, name, cells, len(data), high_null_threshold
        )
        columns.append(summary)
        drift.extend(col_drift)
        if col_high_null is not None:
            high_null.append(col_high_null)

    drift.sort(key=lambda d: (d["line"], d["column"]))
    report["columns"] = columns
    report["anomalies"]["type_drift"] = drift
    report["anomalies"]["high_null_columns"] = high_null
    return report
