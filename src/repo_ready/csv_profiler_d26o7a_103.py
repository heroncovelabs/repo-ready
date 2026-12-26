"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

``profile_csv(text)`` parses CSV text with the stdlib :mod:`csv` module only and
returns a JSON-serializable mapping::

    {
      "dialect": {"delimiter": ",", "quotechar": '"'},
      "row_count": 3,              # data rows, header excluded, blank lines skipped
      "column_count": 2,           # header width
      "columns": [                 # in header order
        {"index": 0, "name": "id", "type": "int", "null_count": 0,
         "null_rate": 0.0, "distinct_count": 3, "min": 1, "max": 3,
         "high_null": False, "drift_lines": [4]},
        ...
      ],
      "anomalies": {
        "ragged_rows": [{"line": 3, "expected": 2, "actual": 3}],
        "duplicate_headers": [{"name": "id", "columns": [0, 2]}],
        "high_null_columns": ["note"],
        "type_drift": [{"line": 4, "column": "id", "expected_type": "int",
                        "actual_type": "string"}],
      },
    }

Column types are ``int``, ``float``, ``bool``, ``iso_date`` or ``string``.  The
most common type among a column's non-null cells decides its type; when the
column holds a float, int cells count as float.  Ties go to the type that
appears first in the column.  Every other non-null cell is type drift and is
reported with its 1-based physical line number.  A column without non-null
cells is typed ``string``.

A missing cell in a short (ragged) row counts as null.  Extra cells beyond the
header are ignored for column statistics but reported as a ragged row.  Min and
max are taken over conforming cells only (``int``/``float`` numerically,
``iso_date``/``string`` lexicographically, ``bool`` not reported).  Line numbers
refer to the physical line where a record starts.  Malformed CSV raises
``ValueError`` with the line number and without echoing the input.
"""

from __future__ import annotations

import csv
import datetime as _dt
import io
import math
import re
from collections import Counter
from typing import Any

DELIMITER_CANDIDATES = (",", ";", "\t", "|")
DEFAULT_HIGH_NULL_THRESHOLD = 0.5
COLUMN_TYPES = ("int", "float", "bool", "iso_date", "string")

_INT_RE = re.compile(r"[+-]?[0-9]+")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_BOOL_VALUES = frozenset({"true", "false"})


def _classify(value: str) -> str:
    """Return the cell kind of a stripped, non-empty value."""
    if value.lower() in _BOOL_VALUES:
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


def _parse_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Parse ``text`` into ``(start_line, fields)`` pairs, skipping blank lines."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, quotechar='"')
    records: list[tuple[int, list[str]]] = []
    previous = 0
    try:
        for fields in reader:
            start = previous + 1
            previous = reader.line_num
            if not fields:
                continue
            records.append((start, fields))
    except csv.Error as exc:
        raise ValueError(f"malformed CSV near line {previous + 1}: {exc}") from None
    return records


def _detect_delimiter(text: str) -> str:
    """Pick the candidate delimiter giving the most consistent field count > 1."""
    best_delimiter = ","
    best_key: tuple[int, int] = (-1, -1)
    for candidate in DELIMITER_CANDIDATES:
        try:
            records = _parse_records(text, candidate)
        except ValueError:
            continue
        counts = Counter(len(fields) for _, fields in records)
        if not counts:
            continue
        modal_width, modal_rows = min(counts.items(), key=lambda kv: (-kv[1], -kv[0]))
        if modal_width <= 1:
            continue
        key = (modal_rows, modal_width)
        if key > best_key:
            best_key = key
            best_delimiter = candidate
    return best_delimiter


def _validate_threshold(threshold: float) -> float:
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise ValueError("high_null_threshold must be a number between 0 and 1")
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("high_null_threshold must be a number between 0 and 1")
    return float(threshold)


def _column_report(
    index: int,
    name: str,
    cells: list[tuple[int, str]],
    row_count: int,
    threshold: float,
) -> tuple[dict[str, Any], list[tuple[int, int, dict[str, Any]]]]:
    """Build the report for one column.

    ``cells`` holds ``(line, stripped_value)`` for every non-null cell in row
    order.  Returns the column report and its type-drift anomalies.
    """
    null_count = row_count - len(cells)
    null_rate = null_count / row_count if row_count else 0.0
    kinds = [(line, value, _classify(value)) for line, value in cells]

    has_float = any(kind == "float" for _, _, kind in kinds)
    if has_float:
        kinds = [(line, value, "float" if kind == "int" else kind) for line, value, kind in kinds]

    counts = Counter(kind for _, _, kind in kinds)
    first_seen: dict[str, int] = {}
    for position, (_, _, kind) in enumerate(kinds):
        first_seen.setdefault(kind, position)
    if counts:
        dominant = min(counts, key=lambda k: (-counts[k], first_seen[k]))
    else:
        dominant = "string"

    drift = [
        (line, index, {"line": line, "column": name, "expected_type": dominant, "actual_type": kind})
        for line, _, kind in kinds
        if kind != dominant
    ]
    drift_lines = [line for line, _, _ in drift]

    conforming = [(value, kind) for _, value, kind in kinds if kind == dominant]
    minimum: Any = None
    maximum: Any = None
    if dominant in ("int", "float"):
        numbers = [int(v) if dominant == "int" else float(v) for v, _ in conforming]
        if numbers:
            minimum, maximum = min(numbers), max(numbers)
    elif dominant in ("iso_date", "string"):
        values = [v for v, _ in conforming]
        if values:
            minimum, maximum = min(values), max(values)

    report = {
        "index": index,
        "name": name,
        "type": dominant,
        "null_count": null_count,
        "null_rate": null_rate,
        "distinct_count": len({value for _, value in cells}),
        "min": minimum,
        "max": maximum,
        "high_null": bool(row_count) and null_rate >= threshold,
        "drift_lines": drift_lines,
    }
    return report, drift


def profile_csv(
    text: str,
    *,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report."""
    threshold = _validate_threshold(high_null_threshold)
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if text.startswith("\ufeff"):
        text = text[1:]

    delimiter = _detect_delimiter(text)
    records = _parse_records(text, delimiter)
    dialect = {"delimiter": delimiter, "quotechar": '"'}

    if not records:
        return {
            "dialect": dialect,
            "row_count": 0,
            "column_count": 0,
            "columns": [],
            "anomalies": {
                "ragged_rows": [],
                "duplicate_headers": [],
                "high_null_columns": [],
                "type_drift": [],
            },
        }

    _, header = records[0]
    data = records[1:]
    width = len(header)

    ragged_rows: list[dict[str, Any]] = []
    for line, fields in data:
        if len(fields) != width:
            ragged_rows.append({"line": line, "expected": width, "actual": len(fields)})

    name_columns: dict[str, list[int]] = {}
    for index, name in enumerate(header):
        name_columns.setdefault(name.strip(), []).append(index)
    duplicate_headers = [
        {"name": name, "columns": indices}
        for name, indices in name_columns.items()
        if len(indices) > 1
    ]
    duplicate_headers.sort(key=lambda entry: entry["columns"][0])

    columns: list[dict[str, Any]] = []
    drift_entries: list[tuple[int, int, dict[str, Any]]] = []
    for index, raw_name in enumerate(header):
        name = raw_name.strip()
        cells: list[tuple[int, str]] = []
        for line, fields in data:
            if index < len(fields):
                value = fields[index].strip()
                if value:
                    cells.append((line, value))
        column, drift = _column_report(index, name, cells, len(data), threshold)
        columns.append(column)
        drift_entries.extend(drift)

    drift_entries.sort(key=lambda item: (item[0], item[1]))
    type_drift = [entry for _, _, entry in drift_entries]
    high_null_columns = [column["name"] for column in columns if column["high_null"]]

    return {
        "dialect": dialect,
        "row_count": len(data),
        "column_count": width,
        "columns": columns,
        "anomalies": {
            "ragged_rows": ragged_rows,
            "duplicate_headers": duplicate_headers,
            "high_null_columns": high_null_columns,
            "type_drift": type_drift,
        },
    }
