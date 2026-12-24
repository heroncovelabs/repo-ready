"""Profile the dialect and schema of CSV text and flag data-quality anomalies.

``profile_csv(text)`` parses CSV text with the standard library :mod:`csv`
module and returns a JSON-serializable report::

    {
        "dialect": {"delimiter": ",", "quotechar": "\\""},
        "row_count": 3,
        "columns": [...],     # one profile per header cell, in header order
        "anomalies": [...],   # sorted by line, then kind, then column index
    }

The first non-blank record is the header; blank lines are skipped and never
counted as rows.  Each cell is classified as one of ``int``, ``float``,
``bool`` (``true``/``false``, any case), ``iso_date`` (``YYYY-MM-DD``) or
``string``; cells matching a null marker (empty, ``na``, ``n/a``, ``null``,
``none``, any case) are nulls.  Cells missing from a short row count as nulls.

A column's type is its most common non-null kind, ties broken in the order
above, with ``int`` widened to ``float`` when both appear.  A column without
any non-null value is typed ``string``.  ``min``/``max`` cover only the values
that conform to the column type (dates as ISO strings) and are ``None`` when
there are none.

Anomalies carry exact 1-based physical line numbers (the line a record starts
on, so quoted multi-line cells do not shift later records):

- ``duplicate_header``: a header name used by more than one column;
- ``ragged_row``: a record whose cell count differs from the header's;
- ``high_null``: a column whose null rate exceeds the threshold, reported on
  the header line with the lines holding the nulls;
- ``type_drift``: a non-null cell whose kind does not fit the column type.

Only the standard library is used.
"""

from __future__ import annotations

import csv
import io
import math
import re
from collections import Counter
from datetime import date
from typing import Any

__all__ = [
    "DEFAULT_NULL_VALUES",
    "TYPE_ORDER",
    "classify_value",
    "detect_delimiter",
    "profile_csv",
]

TYPE_ORDER = ("int", "float", "bool", "iso_date", "string")
DEFAULT_NULL_VALUES = frozenset({"", "na", "n/a", "null", "none"})

_ANOMALY_ORDER = ("duplicate_header", "ragged_row", "high_null", "type_drift")
_CANDIDATE_DELIMITERS = (",", "\t", ";", "|")
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def classify_value(
    value: str, null_values: frozenset[str] = DEFAULT_NULL_VALUES
) -> str | None:
    """Return the kind of a single cell, or ``None`` when it is a null."""
    text = value.strip()
    if text.lower() in null_values:
        return None
    if _INT_RE.fullmatch(text):
        return "int"
    if _FLOAT_RE.fullmatch(text):
        return "float" if math.isfinite(float(text)) else "string"
    if text.lower() in ("true", "false"):
        return "bool"
    if _DATE_RE.fullmatch(text):
        try:
            date.fromisoformat(text)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def detect_delimiter(text: str) -> str:
    """Pick the candidate delimiter occurring most often on the first line.

    Candidates are ``,``, tab, ``;`` and ``|``; ties go to the earlier one and
    a line without any candidate falls back to ``,``.
    """
    first_line = next((line for line in text.splitlines() if line.strip()), "")
    counts = [first_line.count(candidate) for candidate in _CANDIDATE_DELIMITERS]
    best = max(counts, default=0)
    if best == 0:
        return ","
    return _CANDIDATE_DELIMITERS[counts.index(best)]


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    null_values: frozenset[str] = DEFAULT_NULL_VALUES,
    high_null_threshold: float = 0.5,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report.

    ``delimiter`` overrides detection; ``null_values`` are lower-case markers
    compared case-insensitively against stripped cells; a column is
    ``high_null`` when its null rate is strictly above ``high_null_threshold``.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if not 0.0 <= high_null_threshold <= 1.0:
        raise ValueError("high_null_threshold must be between 0 and 1")

    dialect_delimiter = delimiter if delimiter is not None else detect_delimiter(text)
    records = _read_records(text, dialect_delimiter)
    report: dict[str, Any] = {
        "dialect": {"delimiter": dialect_delimiter, "quotechar": '"'},
        "row_count": 0,
        "columns": [],
        "anomalies": [],
    }
    if not records:
        return report

    header_line, header = records[0]
    rows = records[1:]
    names = [cell.strip() for cell in header]
    anomalies: list[dict[str, Any]] = []

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(names):
        positions.setdefault(name, []).append(index)
    for name, indices in positions.items():
        if len(indices) > 1:
            anomalies.append(
                {
                    "kind": "duplicate_header",
                    "line": header_line,
                    "column": name,
                    "indices": indices,
                }
            )

    for line, row in rows:
        if len(row) != len(header):
            anomalies.append(
                {
                    "kind": "ragged_row",
                    "line": line,
                    "expected": len(header),
                    "found": len(row),
                }
            )

    columns = []
    for index, name in enumerate(names):
        cells = [(line, row[index].strip() if index < len(row) else "") for line, row in rows]
        profile, column_anomalies = _profile_column(
            index, name, header_line, cells, null_values, high_null_threshold
        )
        columns.append(profile)
        anomalies.extend(column_anomalies)

    anomalies.sort(key=_anomaly_sort_key)
    report["row_count"] = len(rows)
    report["columns"] = columns
    report["anomalies"] = anomalies
    return report


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return non-blank records paired with the 1-based line they start on."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, quotechar='"')
    records = []
    previous_line = 0
    for row in reader:
        start_line = previous_line + 1
        previous_line = reader.line_num
        if any(cell.strip() for cell in row):
            records.append((start_line, row))
    return records


def _profile_column(
    index: int,
    name: str,
    header_line: int,
    cells: list[tuple[int, str]],
    null_values: frozenset[str],
    high_null_threshold: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    kinds = [(line, value, classify_value(value, null_values)) for line, value in cells]
    null_lines = [line for line, _, kind in kinds if kind is None]
    counts = Counter(kind for _, _, kind in kinds if kind is not None)
    column_type = _infer_type(counts)

    bounds = [
        _coerce(value, column_type)
        for _, value, kind in kinds
        if kind is not None and _fits(kind, column_type)
    ]
    null_rate = round(len(null_lines) / len(cells), 6) if cells else 0.0

    profile = {
        "index": index,
        "name": name,
        "type": column_type,
        "null_count": len(null_lines),
        "null_rate": null_rate,
        "distinct_count": len({value for _, value, kind in kinds if kind is not None}),
        "min": min(bounds) if bounds else None,
        "max": max(bounds) if bounds else None,
    }

    anomalies: list[dict[str, Any]] = []
    if cells and null_rate > high_null_threshold:
        anomalies.append(
            {
                "kind": "high_null",
                "line": header_line,
                "column": name,
                "index": index,
                "null_rate": null_rate,
                "lines": null_lines,
            }
        )
    for line, value, kind in kinds:
        if kind is not None and not _fits(kind, column_type):
            anomalies.append(
                {
                    "kind": "type_drift",
                    "line": line,
                    "column": name,
                    "index": index,
                    "expected": column_type,
                    "found": kind,
                    "value": value,
                }
            )
    return profile, anomalies


def _anomaly_sort_key(anomaly: dict[str, Any]) -> tuple[int, int, int]:
    column = anomaly["indices"][0] if "indices" in anomaly else anomaly.get("index", -1)
    return anomaly["line"], _ANOMALY_ORDER.index(anomaly["kind"]), column


def _infer_type(counts: Counter[str]) -> str:
    if not counts:
        return "string"
    if counts["int"] and counts["float"]:
        counts = Counter(counts)
        counts["float"] += counts.pop("int")
    return max(TYPE_ORDER, key=lambda kind: (counts[kind], -TYPE_ORDER.index(kind)))


def _fits(kind: str, column_type: str) -> bool:
    return kind == column_type or (kind == "int" and column_type == "float")


def _coerce(value: str, column_type: str) -> Any:
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return value.lower() == "true"
    return value
