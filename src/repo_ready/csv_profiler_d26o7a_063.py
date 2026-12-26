"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

``profile_csv`` parses CSV text with the stdlib :mod:`csv` module and returns a
JSON-serializable report describing the detected dialect, one profile per
column (in header order) and a list of data-quality anomalies:

* ``duplicate_header`` -- a header name used by more than one column;
* ``ragged_row`` -- a data row whose field count differs from the header;
* ``type_drift`` -- a cell whose value does not match its column's type;
* ``high_null_column`` -- a column whose null rate exceeds the threshold.

Line numbers are 1-based physical lines of the input; a record spanning
several lines (quoted newlines) is reported at the line where it starts.
Blank lines are skipped and never counted as rows.

Column types are ``int``, ``float``, ``bool``, ``iso_date`` (``YYYY-MM-DD``)
and ``string``.  A column takes the most specific type that a strict majority
of its non-null values is compatible with (integers count towards ``float``),
otherwise ``string``.  Non-null values that are incompatible with the inferred
type are reported as type drift and excluded from the ``min``/``max`` bounds.
"""

from __future__ import annotations

import csv
import io
import json
import re
from collections import Counter
from datetime import date
from typing import Any

NULL_TOKENS = frozenset({"", "na", "n/a", "nan", "null", "none"})
DEFAULT_HIGH_NULL_THRESHOLD = 0.5

_CANDIDATE_DELIMITERS = ",;\t|"
_SNIFF_SAMPLE_CHARS = 64 * 1024
_TYPE_PRIORITY = ("int", "float", "bool", "iso_date")
_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_BOOL_VALUES = {"true": True, "false": False}


def classify_value(value: str) -> str | None:
    """Return the most specific type of a raw cell, or ``None`` when null."""
    text = value.strip()
    if text.lower() in NULL_TOKENS:
        return None
    if text.lower() in _BOOL_VALUES:
        return "bool"
    if _INT_RE.match(text):
        return "int"
    if _FLOAT_RE.match(text):
        return "float"
    if _DATE_RE.match(text):
        try:
            date.fromisoformat(text)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic JSON-serializable report.

    ``delimiter`` overrides dialect sniffing.  A column is flagged as
    ``high_null_column`` when its null rate is strictly greater than
    ``high_null_threshold`` (a fraction between 0 and 1).
    """
    if not 0.0 <= high_null_threshold <= 1.0:
        raise ValueError("high_null_threshold must be between 0 and 1")
    text = text.removeprefix("\N{BYTE ORDER MARK}")
    if delimiter is None:
        delimiter = _sniff_delimiter(text)

    records = _read_records(text, delimiter)
    report: dict[str, Any] = {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "anomalies": [],
    }
    if not records:
        return report

    header_line, header = records[0]
    header = [name.strip() for name in header]
    rows = records[1:]
    width = len(header)
    report["header_line"] = header_line
    report["row_count"] = len(rows)

    anomalies: list[dict[str, Any]] = _duplicate_headers(header, header_line)
    for line, row in rows:
        if len(row) != width:
            anomalies.append(
                {"kind": "ragged_row", "line": line, "expected": width, "actual": len(row)}
            )

    columns = []
    drift: list[dict[str, Any]] = []
    high_null: list[dict[str, Any]] = []
    for index, name in enumerate(header):
        cells = [(line, row[index] if index < len(row) else "") for line, row in rows]
        column, column_drift, null_lines = _profile_column(index, name, cells)
        columns.append(column)
        drift.extend(column_drift)
        if column["null_rate"] > high_null_threshold:
            high_null.append(
                {
                    "kind": "high_null_column",
                    "index": index,
                    "column": name,
                    "null_rate": column["null_rate"],
                    "lines": null_lines,
                }
            )
    drift.sort(key=lambda item: (item["line"], item["index"]))
    anomalies.extend(drift)
    anomalies.extend(high_null)

    report["columns"] = columns
    report["anomalies"] = anomalies
    return report


def render_json(report: dict[str, Any]) -> str:
    """Serialize a report to stable, pretty-printed JSON."""
    return json.dumps(report, indent=2, sort_keys=True)


def _sniff_delimiter(text: str) -> str:
    try:
        dialect = csv.Sniffer().sniff(text[:_SNIFF_SAMPLE_CHARS], delimiters=_CANDIDATE_DELIMITERS)
    except csv.Error:
        return ","
    return dialect.delimiter


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, quotechar='"')
    records = []
    previous_line = 0
    for fields in reader:
        start_line = previous_line + 1
        previous_line = reader.line_num
        if fields and any(field.strip() for field in fields):
            records.append((start_line, fields))
    return records


def _duplicate_headers(header: list[str], header_line: int) -> list[dict[str, Any]]:
    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header):
        positions.setdefault(name, []).append(index)
    return [
        {"kind": "duplicate_header", "line": header_line, "name": name, "indexes": indexes}
        for name, indexes in positions.items()
        if len(indexes) > 1
    ]


def _infer_type(kinds: Counter[str], non_null: int) -> str:
    compatible = {
        "int": kinds["int"],
        "float": kinds["float"] + kinds["int"],
        "bool": kinds["bool"],
        "iso_date": kinds["iso_date"],
    }
    best = max(_TYPE_PRIORITY, key=lambda kind: (compatible[kind], -_TYPE_PRIORITY.index(kind)))
    if compatible[best] * 2 > non_null:
        return best
    return "string"


def _is_compatible(kind: str, column_type: str) -> bool:
    return kind == column_type or column_type == "string" or (kind, column_type) == ("int", "float")


def _convert(text: str, column_type: str) -> Any:
    if column_type == "int":
        return int(text)
    if column_type == "float":
        return float(text)
    if column_type == "bool":
        return _BOOL_VALUES[text.lower()]
    return text


def _profile_column(
    index: int, name: str, cells: list[tuple[int, str]]
) -> tuple[dict[str, Any], list[dict[str, Any]], list[int]]:
    classified = [(line, raw.strip(), classify_value(raw)) for line, raw in cells]
    null_lines = [line for line, _, kind in classified if kind is None]
    present = [(line, text, kind) for line, text, kind in classified if kind is not None]
    kinds = Counter(kind for _, _, kind in present)
    column_type = _infer_type(kinds, len(present))

    values = []
    drift = []
    for line, text, kind in present:
        if _is_compatible(kind, column_type):
            values.append(_convert(text, column_type))
        else:
            drift.append(
                {
                    "kind": "type_drift",
                    "line": line,
                    "index": index,
                    "column": name,
                    "expected": column_type,
                    "actual": kind,
                    "value": text,
                }
            )

    row_count = len(cells)
    column = {
        "index": index,
        "name": name,
        "type": column_type,
        "null_count": len(null_lines),
        "null_rate": round(len(null_lines) / row_count, 6) if row_count else 0.0,
        "distinct_count": len({text for _, text, _ in present}),
        "min": min(values) if values else None,
        "max": max(values) if values else None,
        "type_counts": {kind: kinds[kind] for kind in sorted(kinds)},
    }
    return column, drift, null_lines
