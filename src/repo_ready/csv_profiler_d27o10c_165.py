"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

:func:`profile_csv` reads CSV text with the standard :mod:`csv` module only and
returns a plain, JSON-serializable dict.  Columns are reported in header order.

Type inference
--------------
Each non-null cell (after stripping surrounding whitespace) is classified as
``int``, ``float``, ``bool`` (``true``/``false``, any case), ``iso_date``
(``YYYY-MM-DD`` that is a real calendar date) or ``string``.  A cell that is
empty after stripping is null.

* Once a column holds at least one ``float`` cell, its ``int`` cells count as
  ``float``.
* The column type is the most common type among its non-null cells.  A tie is
  broken by the type seen first in the column.
* A column with no non-null cells is typed ``string``.

Every other non-null cell is type drift and is reported with its 1-based line.

Anomalies
---------
``ragged_rows``
    Data records whose field count differs from the header's.  Missing cells
    of a short row count as null in that column; cells beyond the header are
    ignored by the column statistics.
``duplicate_headers``
    Header names (after stripping) that occur more than once.
``high_null_columns``
    Columns whose null rate is at least ``high_null_threshold``.
``type_drift``
    Non-conforming non-null cells, with the 1-based physical line on which the
    record starts.

Line numbers count physical lines, so a quoted field spanning several lines
is reported at the line where its record starts.  Blank lines are skipped and
are not records.  Column ``index`` values are 0-based.
"""

from __future__ import annotations

import csv
import io
import re
from collections import Counter
from datetime import date
from typing import Any

__all__ = ["profile_csv", "classify_cell", "DEFAULT_HIGH_NULL_THRESHOLD"]

DEFAULT_HIGH_NULL_THRESHOLD = 0.5

_INT_RE = re.compile(r"[+-]?[0-9]+")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+\.[0-9]*|\.[0-9]+|[0-9]+)(?:[eE][+-]?[0-9]+)?")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


def classify_cell(value: str) -> str:
    """Return the type name of one stripped, non-empty cell value."""
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value):
        return "float"
    if value.lower() in ("true", "false"):
        return "bool"
    if _DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _records(text: str, delimiter: str, quotechar: str):
    """Yield ``(start_line, row)`` for every CSV record, blank lines included."""
    reader = csv.reader(
        io.StringIO(text, newline=""), delimiter=delimiter, quotechar=quotechar
    )
    while True:
        start_line = reader.line_num + 1
        try:
            row = next(reader)
        except StopIteration:
            return
        yield start_line, row


def _bounds(dominant: str, conforming: list[str]) -> tuple[Any, Any]:
    if not conforming or dominant == "bool":
        return None, None
    if dominant == "int":
        values: list[Any] = [int(v) for v in conforming]
    elif dominant == "float":
        values = [float(v) for v in conforming]
    else:  # iso_date and string: ISO dates and strings sort lexicographically
        values = conforming
    return min(values), max(values)


def _profile_column(
    index: int,
    name: str,
    cells: list[tuple[int, str]],
    high_null_threshold: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    nonnull = [(line, v) for line, v in cells if v != ""]
    null_count = len(cells) - len(nonnull)

    raw = [(line, v, classify_cell(v)) for line, v in nonnull]
    has_float = any(t == "float" for _, _, t in raw)
    typed: list[tuple[int, str, str]] = []
    for line, v, t in raw:
        typed.append((line, v, "float" if (t == "int" and has_float) else t))

    counts: Counter[str] = Counter(t for _, _, t in typed)
    first_seen: dict[str, int] = {}
    for position, (_, _, t) in enumerate(typed):
        first_seen.setdefault(t, position)
    if counts:
        dominant = max(counts, key=lambda t: (counts[t], -first_seen[t]))
    else:
        dominant = "string"

    conforming = [v for _, v, t in typed if t == dominant]
    minimum, maximum = _bounds(dominant, conforming)
    null_rate = (null_count / len(cells)) if cells else 0.0

    column = {
        "index": index,
        "name": name,
        "type": dominant,
        "null_count": null_count,
        "null_rate": null_rate,
        "distinct_count": len({v for _, v in nonnull}),
        "min": minimum,
        "max": maximum,
        "drift_count": sum(1 for _, _, t in typed if t != dominant),
    }
    drift = [
        {
            "line": line,
            "column": name,
            "index": index,
            "value": v,
            "expected": dominant,
            "actual": t,
        }
        for line, v, t in typed
        if t != dominant
    ]
    return column, drift


def profile_csv(
    text: str,
    *,
    delimiter: str = ",",
    quotechar: str = '"',
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` whose first non-blank record is the header.

    Returns a dict with ``dialect``, ``header_line``, ``row_count``,
    ``column_count``, ``columns`` (header order), ``ragged_rows``,
    ``duplicate_headers``, ``high_null_columns`` and ``type_drift``.  Empty or
    blank input yields no header, zero rows and no columns.
    """
    if not 0.0 <= high_null_threshold <= 1.0:
        raise ValueError("high_null_threshold must be between 0.0 and 1.0")

    records = [(line, row) for line, row in _records(text, delimiter, quotechar) if row]
    report: dict[str, Any] = {
        "dialect": {"delimiter": delimiter, "quotechar": quotechar},
        "header_line": None,
        "row_count": 0,
        "column_count": 0,
        "columns": [],
        "ragged_rows": [],
        "duplicate_headers": [],
        "high_null_columns": [],
        "type_drift": [],
    }
    if not records:
        return report

    header_line, raw_header = records[0]
    data = records[1:]
    names = [h.strip() for h in raw_header]
    width = len(names)

    report["header_line"] = header_line
    report["row_count"] = len(data)
    report["column_count"] = width

    for line, row in data:
        if len(row) != width:
            report["ragged_rows"].append(
                {"line": line, "expected": width, "actual": len(row)}
            )

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(names):
        positions.setdefault(name, []).append(index)
    report["duplicate_headers"] = [
        {"name": name, "indices": idxs}
        for name, idxs in positions.items()
        if len(idxs) > 1
    ]

    for index, name in enumerate(names):
        cells = [
            (line, row[index].strip() if index < len(row) else "")
            for line, row in data
        ]
        column, drift = _profile_column(index, name, cells, high_null_threshold)
        report["columns"].append(column)
        report["type_drift"].extend(drift)
        if cells and column["null_rate"] >= high_null_threshold:
            report["high_null_columns"].append(
                {"name": name, "index": index, "null_rate": column["null_rate"]}
            )

    report["type_drift"].sort(key=lambda d: (d["line"], d["index"]))
    return report
