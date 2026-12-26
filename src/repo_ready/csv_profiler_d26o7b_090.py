"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

The profiler works on CSV text using only the standard library (:mod:`csv`).
It detects a delimiter, infers a type for every column, and reports null
rates, distinct counts and min/max bounds.  It also reports anomalies with
exact 1-based physical line numbers:

* ``ragged_rows``: data rows whose field count differs from the header.
* ``duplicate_headers``: header names that occur more than once.
* ``high_null_columns``: columns whose null rate exceeds a threshold.
* ``type_drift``: values in a mixed-type column that disagree with the
  column's dominant value type.

Column types are ``int``, ``float``, ``bool``, ``iso_date`` or ``string``.
A column is typed by its non-null values: all ints give ``int``, ints and
floats give ``float``, a single other kind gives that kind, and anything
else gives ``string``.  Empty cells are nulls.  Ragged rows are excluded
from column statistics.

Output is a plain ``dict`` of JSON-serializable values; columns are listed
in header order and anomalies are listed in line order.
"""

from __future__ import annotations

import csv
import datetime as _dt
import io
import re
from collections import Counter
from typing import Any

__all__ = ["DEFAULT_HIGH_NULL_THRESHOLD", "profile_csv"]

DEFAULT_HIGH_NULL_THRESHOLD = 0.5

_CANDIDATE_DELIMITERS = (",", ";", "\t", "|")
_TYPE_ORDER = ("int", "float", "bool", "iso_date", "string")
_INT_RE = re.compile(r"[+-]?[0-9]+")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank CSV record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records: list[tuple[int, list[str]]] = []
    start = 1
    for fields in reader:
        end = reader.line_num
        if fields:
            records.append((start, fields))
        start = end + 1
    return records


def _detect_delimiter(text: str) -> str:
    """Pick the candidate delimiter giving the most rows at a common width >= 2.

    Ties are resolved by candidate order, so the result is deterministic.
    Falls back to ``","``.
    """
    best = ","
    best_key = (0, 0)
    for candidate in _CANDIDATE_DELIMITERS:
        widths = Counter(len(fields) for _, fields in _read_records(text, candidate))
        if not widths:
            continue
        width, hits = max(widths.items(), key=lambda kv: (kv[1], kv[0]))
        if width < 2:
            continue
        key = (hits, width)
        if key > best_key:
            best, best_key = candidate, key
    return best


def _value_type(value: str) -> str:
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value):
        return "float"
    if value.lower() in ("true", "false"):
        return "bool"
    if _DATE_RE.fullmatch(value):
        try:
            _dt.date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _column_type(counts: Counter[str]) -> str:
    kinds = set(counts)
    if not kinds:
        return "string"
    if kinds <= {"int", "float"}:
        return "float" if "float" in kinds else "int"
    if len(kinds) == 1:
        return next(iter(kinds))
    return "string"


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report.

    ``delimiter`` overrides dialect detection.  A column is high-null when its
    null rate is strictly greater than ``high_null_threshold`` (0.0 to 1.0).
    """
    if not 0.0 <= high_null_threshold <= 1.0:
        raise ValueError("high_null_threshold must be between 0.0 and 1.0")
    if delimiter is None:
        delimiter = _detect_delimiter(text)

    records = _read_records(text, delimiter)
    header_line, header = records[0] if records else (1, [])
    names = [h.strip() for h in header]
    width = len(names)
    data = records[1:]

    ragged_rows: list[dict[str, int]] = []
    valid: list[tuple[int, list[str]]] = []
    for line, fields in data:
        if len(fields) != width:
            ragged_rows.append({"line": line, "expected": width, "actual": len(fields)})
        else:
            valid.append((line, [f.strip() for f in fields]))

    n_valid = len(valid)
    columns: list[dict[str, Any]] = []
    type_drift: list[dict[str, Any]] = []
    high_null: list[dict[str, Any]] = []

    for idx, name in enumerate(names):
        non_null = [(line, fields[idx]) for line, fields in valid if fields[idx] != ""]
        null_count = n_valid - len(non_null)
        types = [_value_type(v) for _, v in non_null]
        counts = Counter(types)
        col_type = _column_type(counts)

        if col_type == "string" and len(counts) > 1:
            dominant = max(_TYPE_ORDER, key=lambda t: (counts.get(t, 0), -_TYPE_ORDER.index(t)))
            for (line, value), vtype in zip(non_null, types):
                if vtype != dominant and not (vtype == "int" and dominant == "float"):
                    type_drift.append(
                        {
                            "line": line,
                            "column": name,
                            "column_index": idx + 1,
                            "value": value,
                            "expected": dominant,
                            "actual": vtype,
                        }
                    )

        min_value: Any = None
        max_value: Any = None
        if col_type == "int":
            nums = [int(v) for _, v in non_null]
            if nums:
                min_value, max_value = min(nums), max(nums)
        elif col_type == "float":
            nums_f = [float(v) for _, v in non_null]
            if nums_f:
                min_value, max_value = min(nums_f), max(nums_f)
        elif col_type in ("iso_date", "string"):
            raws = [v for _, v in non_null]
            if raws:
                min_value, max_value = min(raws), max(raws)

        null_rate = round(null_count / n_valid, 6) if n_valid else 0.0
        if null_rate > high_null_threshold:
            high_null.append({"column": name, "column_index": idx + 1, "null_rate": null_rate})

        columns.append(
            {
                "index": idx + 1,
                "name": name,
                "type": col_type,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({v for _, v in non_null}),
                "min": min_value,
                "max": max_value,
            }
        )

    positions: dict[str, list[int]] = {}
    for idx, name in enumerate(names):
        positions.setdefault(name, []).append(idx + 1)
    duplicate_headers = [
        {"name": name, "columns": cols, "line": header_line}
        for name, cols in positions.items()
        if len(cols) > 1
    ]

    type_drift.sort(key=lambda d: (d["line"], d["column_index"]))

    return {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "row_count": len(data),
        "valid_row_count": n_valid,
        "columns": columns,
        "anomalies": {
            "ragged_rows": ragged_rows,
            "duplicate_headers": duplicate_headers,
            "high_null_columns": high_null,
            "type_drift": type_drift,
        },
    }
