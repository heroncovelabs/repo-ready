"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

Pure standard library (:mod:`csv`, :mod:`datetime`, :mod:`re`).  The entry
point :func:`profile_csv` takes CSV text and returns a JSON-serializable
dict with:

- ``dialect``: the detected delimiter, quote character and line terminator
  style (chosen from a fixed candidate set, so the result is deterministic);
- ``columns``: one entry per header column, in header order, with the
  inferred ``type`` (``int``, ``float``, ``bool``, ``iso_date`` or
  ``string``), ``null_rate``, ``distinct_count`` and ``min``/``max`` bounds;
- ``anomalies``: ragged rows, duplicate header names, high-null columns and
  type-drift rows, each carrying an exact 1-based ``line`` number.

Line numbers count physical lines of the input text, header included, so a
record spanning several physical lines reports the line where it starts.
"""

from __future__ import annotations

import csv
import io
import re
from datetime import date
from typing import Any

__all__ = ["profile_csv", "detect_dialect", "COLUMN_TYPES", "HIGH_NULL_RATE"]

#: Column types from most to least specific (``string`` is the fallback).
COLUMN_TYPES = ("int", "float", "bool", "iso_date", "string")

#: A column is reported as high-null when its null rate reaches this value.
HIGH_NULL_RATE = 0.5

_DELIMITER_CANDIDATES = (",", ";", "\t", "|")
_NULL_TOKENS = frozenset({"", "null", "none", "na", "n/a", "nan"})
_BOOL_TOKENS = frozenset({"true", "false", "yes", "no"})
_INT_RE = re.compile(r"[+-]?\d+\Z")
_FLOAT_RE = re.compile(r"[+-]?(\d+\.\d*|\.\d+|\d+)([eE][+-]?\d+)?\Z")
_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}\Z")


def _check_text(text: object) -> str:
    if not isinstance(text, str):
        raise TypeError(f"CSV text must be str, got {type(text).__name__}")
    return text


def detect_dialect(text: str) -> dict[str, Any]:
    """Return the delimiter, quote character and line terminator of ``text``.

    The delimiter is the candidate (``,``, ``;``, tab or ``|``) that splits
    the first non-empty line into the most fields, ties going to the earliest
    candidate; the quote character is always ``"``.  Raises
    :class:`TypeError` for non-string input.
    """
    text = _check_text(text)
    first = next((line for line in text.splitlines() if line.strip()), "")
    delimiter = max(
        _DELIMITER_CANDIDATES,
        key=lambda d: (len(next(csv.reader([first], delimiter=d), [])), -_DELIMITER_CANDIDATES.index(d)),
    )
    if "\r\n" in text:
        terminator = "\\r\\n"
    elif "\r" in text:
        terminator = "\\r"
    elif "\n" in text:
        terminator = "\\n"
    else:
        terminator = "none"
    return {"delimiter": delimiter, "quotechar": '"', "line_terminator": terminator}


def _classify(value: str) -> str:
    """Return the most specific type name for one non-null cell value."""
    if _INT_RE.match(value):
        return "int"
    if _FLOAT_RE.match(value):
        return "float"
    if value.lower() in _BOOL_TOKENS:
        return "bool"
    if _ISO_DATE_RE.match(value):
        try:
            date.fromisoformat(value)
            return "iso_date"
        except ValueError:
            return "string"
    return "string"


def _is_null(value: str) -> bool:
    return value.strip().lower() in _NULL_TOKENS


# Type-lattice widening: a column keeps the narrowest type that fits every
# non-null value; int and float widen to float, anything else to string.
def _unify(current: str | None, new: str) -> str:
    if current is None or current == new:
        return new
    if {current, new} == {"int", "float"}:
        return "float"
    return "string"


def _bounds(values: list[str], column_type: str) -> tuple[Any, Any]:
    if not values:
        return None, None
    if column_type == "int":
        nums = [int(v) for v in values]
        return min(nums), max(nums)
    if column_type == "float":
        nums = [float(v) for v in values]
        return min(nums), max(nums)
    if column_type == "iso_date":
        return min(values), max(values)
    if column_type == "bool":
        return None, None
    return min(values), max(values)



def _column_type(classes: list[str]) -> str:
    """Pick the majority class; int cells count towards float when present.

    Ties go to the earlier entry of :data:`COLUMN_TYPES`, so the choice is
    deterministic.  An empty list (all cells null) yields ``string``.
    """
    if not classes:
        return "string"
    counts = {t: classes.count(t) for t in COLUMN_TYPES}
    if counts["float"]:
        counts["float"] += counts["int"]
        counts["int"] = 0
    best = max(COLUMN_TYPES, key=lambda t: (counts[t], -COLUMN_TYPES.index(t)))
    return best


def _fits(cell_class: str, column_type: str) -> bool:
    return cell_class == column_type or (column_type == "float" and cell_class == "int")


def profile_csv(text: str, *, high_null_rate: float = HIGH_NULL_RATE) -> dict[str, Any]:
    """Profile CSV ``text`` and report its schema and data-quality anomalies.

    The first record is the header.  Blank physical lines are skipped.
    Each column's type is its majority cell class (see :data:`COLUMN_TYPES`);
    for non-``string`` columns, cells of another class are reported as
    ``type_drift``.  Rows whose field count differs from the header are
    reported as ``ragged_rows``; duplicate header names as
    ``duplicate_headers``; columns whose null rate reaches
    ``high_null_rate`` as ``high_null_columns``.

    Raises :class:`TypeError` for non-string text and :class:`ValueError`
    for a ``high_null_rate`` outside ``[0, 1]``.  Empty text yields an
    empty profile with no columns.
    """
    text = _check_text(text)
    if isinstance(high_null_rate, bool) or not isinstance(high_null_rate, (int, float)):
        raise TypeError("high_null_rate must be a number")
    if not 0 <= high_null_rate <= 1:
        raise ValueError(f"high_null_rate must be within [0, 1], got {high_null_rate!r}")

    dialect = detect_dialect(text)
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=dialect["delimiter"])
    records: list[tuple[int, list[str]]] = []
    while True:
        start = reader.line_num + 1
        try:
            row = next(reader)
        except StopIteration:
            break
        if row:
            records.append((start, row))

    report: dict[str, Any] = {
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
    if not records:
        return report

    header_line, header = records[0]
    data = records[1:]
    report["column_count"] = len(header)
    report["row_count"] = len(data)
    anomalies = report["anomalies"]

    seen: dict[str, int] = {}
    for index, name in enumerate(header):
        if name in seen:
            anomalies["duplicate_headers"].append(
                {"line": header_line, "name": name, "first_index": seen[name], "index": index}
            )
        else:
            seen[name] = index

    for line, row in data:
        if len(row) != len(header):
            anomalies["ragged_rows"].append(
                {"line": line, "expected": len(header), "actual": len(row)}
            )

    for index, name in enumerate(header):
        cells = [(line, row[index]) for line, row in data if index < len(row)]
        non_null = [(line, value) for line, value in cells if not _is_null(value)]
        classes = [_classify(value) for _, value in non_null]
        column_type = _column_type(classes)
        values = [value for _, value in non_null]
        null_rate = round((len(cells) - len(non_null)) / len(cells), 4) if cells else 0.0
        clean = [value for _, value in non_null if _fits(_classify(value), column_type)]
        low, high = _bounds(clean, column_type)
        report["columns"].append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "null_rate": null_rate,
                "distinct_count": len(set(values)),
                "min": low,
                "max": high,
            }
        )
        if cells and null_rate >= high_null_rate:
            anomalies["high_null_columns"].append({"column": name, "null_rate": null_rate})
        if column_type != "string":
            for line, value in non_null:
                if not _fits(_classify(value), column_type):
                    anomalies["type_drift"].append(
                        {"line": line, "column": name, "expected_type": column_type, "value": value}
                    )

    anomalies["type_drift"].sort(key=lambda d: (d["line"], header.index(d["column"])))
    return report
