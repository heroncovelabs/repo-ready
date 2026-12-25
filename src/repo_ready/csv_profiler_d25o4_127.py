"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the stdlib :mod:`csv` module and
returns a plain, JSON-serializable dict.  Every column is profiled in header
order with its inferred type (``int``, ``float``, ``bool``, ``iso_date`` or
``string``), null rate, distinct count and min/max bounds.

The inferred type of a column is its dominant value type: the type matched by
the most non-null cells, where ``int`` cells also count towards ``float``.
Ties are broken by the fixed order of :data:`TYPES`.  Cells whose type does
not fit the dominant type are reported as type drift, and min/max bounds are
computed only over cells that fit it.

Anomalies carry exact 1-based physical line numbers of the record start, so
quoted fields spanning several lines and blank lines are accounted for:

* ``ragged_rows`` - records whose field count differs from the header's.
  Missing cells are profiled as nulls and extra cells are ignored.
* ``duplicate_headers`` - header names used by more than one column.
* ``high_null_columns`` - columns whose null rate reaches the threshold.
* ``type_drift`` - cells whose type does not fit their column's type.

The output only depends on the input text and options, so equal inputs
always yield equal reports.
"""

from __future__ import annotations

import csv
import io
import re
from collections import Counter
from datetime import date
from typing import Any

INT = "int"
FLOAT = "float"
BOOL = "bool"
ISO_DATE = "iso_date"
STRING = "string"

# Tie-break order when several types match equally many cells.
TYPES = (BOOL, INT, FLOAT, ISO_DATE, STRING)

DEFAULT_NULL_THRESHOLD = 0.5
NULL_TOKENS = frozenset({"", "na", "n/a", "nan", "null", "none"})

_BOOL_VALUES = {"true": True, "false": False}
_SNIFF_DELIMITERS = ",;\t|"
_SNIFF_SAMPLE_CHARS = 65536
_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?$")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def classify_value(value: str) -> str | None:
    """Return the type of a single cell, or ``None`` when it is null."""
    text = value.strip()
    lowered = text.lower()
    if lowered in NULL_TOKENS:
        return None
    if lowered in _BOOL_VALUES:
        return BOOL
    if _INT_RE.match(text):
        return INT
    if _FLOAT_RE.match(text):
        return FLOAT
    if _ISO_DATE_RE.match(text):
        try:
            date.fromisoformat(text)
        except ValueError:
            return STRING
        return ISO_DATE
    return STRING


def detect_delimiter(text: str) -> str:
    """Sniff the delimiter among ``, ; TAB |``, falling back to a comma."""
    try:
        dialect = csv.Sniffer().sniff(
            text[:_SNIFF_SAMPLE_CHARS], delimiters=_SNIFF_DELIMITERS
        )
    except csv.Error:
        return ","
    return dialect.delimiter


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    null_threshold: float = DEFAULT_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile ``text`` and return a JSON-serializable report.

    ``delimiter`` overrides sniffing.  Columns whose null rate is at least
    ``null_threshold`` are reported as high-null columns.
    """
    if delimiter is None:
        delimiter = detect_delimiter(text)
    records = _read_records(text, delimiter)
    report: dict[str, Any] = {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header_line": None,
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

    header_line, header = records[0]
    rows = records[1:]
    anomalies = report["anomalies"]
    report["header_line"] = header_line
    report["row_count"] = len(rows)

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header, start=1):
        positions.setdefault(name, []).append(index)
    anomalies["duplicate_headers"] = [
        {"name": name, "line": header_line, "columns": indexes}
        for name, indexes in positions.items()
        if len(indexes) > 1
    ]

    for line, row in rows:
        if len(row) != len(header):
            anomalies["ragged_rows"].append(
                {"line": line, "expected": len(header), "actual": len(row)}
            )

    for index, name in enumerate(header):
        cells = [
            (line, row[index] if index < len(row) else "") for line, row in rows
        ]
        column, drift, null_lines = _profile_column(index + 1, name, cells)
        report["columns"].append(column)
        anomalies["type_drift"].extend(drift)
        if rows and column["null_rate"] >= null_threshold:
            anomalies["high_null_columns"].append(
                {
                    "column": name,
                    "index": index + 1,
                    "null_rate": column["null_rate"],
                    "lines": null_lines,
                }
            )

    anomalies["type_drift"].sort(key=lambda item: (item["line"], item["index"]))
    return report


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank CSV record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    previous_end = 0
    for row in reader:
        start = previous_end + 1
        previous_end = reader.line_num
        if row:
            records.append((start, row))
    return records


def _profile_column(
    index: int, name: str, cells: list[tuple[int, str]]
) -> tuple[dict[str, Any], list[dict[str, Any]], list[int]]:
    """Profile one column; return its summary, drift cells and null lines."""
    typed = []
    null_lines = []
    for line, raw in cells:
        kind = classify_value(raw)
        if kind is None:
            null_lines.append(line)
        else:
            typed.append((line, raw.strip(), kind))

    column_type = _dominant_type(Counter(kind for _, _, kind in typed))
    fitting = []
    drift = []
    for line, value, kind in typed:
        if _fits(kind, column_type):
            fitting.append(value)
        else:
            drift.append(
                {
                    "line": line,
                    "column": name,
                    "index": index,
                    "value": value,
                    "expected": column_type,
                    "actual": kind,
                }
            )

    bounds = [_convert(value, column_type) for value in fitting]
    summary = {
        "name": name,
        "index": index,
        "type": column_type,
        "null_count": len(null_lines),
        "null_rate": round(len(null_lines) / len(cells), 6) if cells else 0.0,
        "distinct_count": len({value for _, value, _ in typed}),
        "min": min(bounds) if bounds else None,
        "max": max(bounds) if bounds else None,
    }
    return summary, drift, null_lines


def _dominant_type(counts: Counter[str]) -> str:
    if not counts:
        return STRING
    scores = {kind: counts[kind] for kind in TYPES}
    scores[FLOAT] += counts[INT] if counts[FLOAT] else 0
    return max(TYPES, key=lambda kind: (scores[kind], -TYPES.index(kind)))


def _fits(kind: str, column_type: str) -> bool:
    return kind == column_type or (kind == INT and column_type == FLOAT)


def _convert(value: str, column_type: str) -> Any:
    if column_type == INT:
        return int(value)
    if column_type == FLOAT:
        return float(value)
    if column_type == BOOL:
        return _BOOL_VALUES[value.lower()]
    return value
