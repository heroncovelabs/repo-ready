"""Deterministic CSV dialect, schema and data-quality profiler.

``profile_csv(text)`` reads CSV text with the stdlib :mod:`csv` module only and
returns a JSON-serializable report::

    {
      "dialect": {"delimiter": ",", "quotechar": '"'},
      "row_count": 4,
      "column_count": 2,
      "columns": [
        {"index": 1, "name": "a", "type": "int", "null_count": 0,
         "null_rate": 0.0, "distinct_count": 4, "min": 1, "max": 4},
        ...
      ],
      "anomalies": [
        {"kind": "type_drift", "line": 4, "column": "a", "expected": "int",
         "observed": "string"},
        ...
      ],
    }

Column types are ``int``, ``float``, ``bool``, ``iso_date`` or ``string``.
A column's type is the most common type among its non-null cells; an ``int``
cell counts as ``float`` once the column holds at least one ``float`` cell.
Ties go to the earlier entry of ``TYPE_PRIORITY``.  Every other non-null cell
is reported as ``type_drift`` with its 1-based physical line number, however
short the column is.  A cell is null when it is missing (ragged short row) or
empty/whitespace-only.  A column with no non-null cells is typed ``string``.

Anomalies reported: ``duplicate_header``, ``ragged_row`` (row length differs
from the header), ``type_drift`` and ``high_null`` (null rate at or above the
threshold).  Anomalies are sorted by line, kind and column position.  Line
numbers are 1-based physical lines and point at the first line of the record,
so multi-line quoted fields are handled.  Blank lines are skipped.  Output
depends only on the input text.
"""

from __future__ import annotations

import csv
import datetime as _dt
import io
import re
from typing import Any

TYPE_PRIORITY = ("int", "float", "bool", "iso_date", "string")
SNIFF_DELIMITERS = ",;\t|"
DEFAULT_HIGH_NULL_THRESHOLD = 0.5
SNIFF_SAMPLE_CHARS = 8192

_INT_RE = re.compile(r"[+-]?[0-9]+")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


def _classify(value: str) -> str:
    """Return the type of one stripped, non-empty cell."""
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value):
        return "float"
    lowered = value.lower()
    if lowered in ("true", "false"):
        return "bool"
    if _DATE_RE.fullmatch(value):
        try:
            _dt.date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _sniff_dialect(text: str) -> tuple[str, str]:
    """Return ``(delimiter, quotechar)`` using a fixed candidate set."""
    try:
        dialect = csv.Sniffer().sniff(text[:SNIFF_SAMPLE_CHARS], delimiters=SNIFF_DELIMITERS)
        return dialect.delimiter, dialect.quotechar or '"'
    except csv.Error:
        return ",", '"'


def _read_records(text: str, delimiter: str, quotechar: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, row)`` for each non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, quotechar=quotechar)
    records: list[tuple[int, list[str]]] = []
    while True:
        start = reader.line_num + 1
        try:
            row = next(reader)
        except StopIteration:
            break
        if row:
            records.append((start, row))
    return records


def profile_csv(text: str, *, high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic JSON-serializable report."""
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if isinstance(high_null_threshold, bool) or not isinstance(high_null_threshold, (int, float)):
        raise TypeError("high_null_threshold must be a number")
    if not 0.0 <= high_null_threshold <= 1.0:
        raise ValueError("high_null_threshold must be between 0 and 1")

    delimiter, quotechar = _sniff_dialect(text)
    records = _read_records(text, delimiter, quotechar)
    dialect = {"delimiter": delimiter, "quotechar": quotechar}
    if not records:
        return {"dialect": dialect, "row_count": 0, "column_count": 0, "columns": [], "anomalies": []}

    header_line, header = records[0]
    data = records[1:]
    width = len(header)
    row_count = len(data)
    anomalies: list[dict[str, Any]] = []

    # Duplicate header names: one anomaly per repeated name, on the header line.
    positions: dict[str, list[int]] = {}
    for position, name in enumerate(header, start=1):
        positions.setdefault(name, []).append(position)
    for name, where in positions.items():
        if len(where) > 1:
            anomalies.append({
                "kind": "duplicate_header", "line": header_line, "column": name,
                "positions": where, "_index": where[0],
            })

    # Ragged rows.
    for line, row in data:
        if len(row) != width:
            anomalies.append({
                "kind": "ragged_row", "line": line, "expected": width,
                "found": len(row), "_index": -1,
            })

    columns: list[dict[str, Any]] = []
    for index in range(width):
        name = header[index]
        cells: list[tuple[int, str | None]] = []
        for line, row in data:
            if index < len(row):
                value = row[index].strip()
                cells.append((line, value if value else None))
            else:
                cells.append((line, None))

        typed: list[tuple[int, str, str]] = []  # (line, value, type)
        counts = {kind: 0 for kind in TYPE_PRIORITY}
        distinct: set[str] = set()
        null_count = 0
        for line, value in cells:
            if value is None:
                null_count += 1
                continue
            kind = _classify(value)
            typed.append((line, value, kind))
            distinct.add(value)
            counts[kind] += 1

        # int counts as float once the column holds a float.
        if counts["float"]:
            counts["float"] += counts["int"]
            counts["int"] = 0

        if typed:
            dominant = max(TYPE_PRIORITY, key=lambda k: (counts[k], -TYPE_PRIORITY.index(k)))
        else:
            dominant = "string"

        for line, value, kind in typed:
            effective = "float" if (kind == "int" and dominant == "float") else kind
            if effective != dominant:
                anomalies.append({
                    "kind": "type_drift", "line": line, "column": name,
                    "expected": dominant, "observed": kind, "_index": index,
                })

        min_value: Any = None
        max_value: Any = None
        conforming = [value for _, value, kind in typed
                      if (kind == "int" and dominant == "float") or kind == dominant]
        if conforming and dominant in ("int", "float"):
            numbers = [int(v) if dominant == "int" else float(v) for v in conforming]
            min_value, max_value = min(numbers), max(numbers)
        elif conforming and dominant in ("iso_date", "string"):
            min_value, max_value = min(conforming), max(conforming)

        null_rate = round(null_count / row_count, 6) if row_count else 0.0
        if row_count and null_rate >= high_null_threshold:
            anomalies.append({
                "kind": "high_null", "column": name, "null_rate": null_rate,
                "threshold": high_null_threshold, "_index": index,
            })

        columns.append({
            "index": index + 1,
            "name": name,
            "type": dominant,
            "null_count": null_count,
            "null_rate": null_rate,
            "distinct_count": len(distinct),
            "min": min_value,
            "max": max_value,
        })

    anomalies.sort(key=lambda a: (a.get("line", 0), a["kind"], a["_index"]))
    for anomaly in anomalies:
        del anomaly["_index"]

    return {
        "dialect": dialect,
        "row_count": row_count,
        "column_count": width,
        "columns": columns,
        "anomalies": anomalies,
    }
