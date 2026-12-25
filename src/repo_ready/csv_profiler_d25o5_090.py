"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the stdlib :mod:`csv` module and
returns a deterministic, JSON-serializable report.  The first non-blank
record is the header; every later non-blank record is a data row.

Each column gets an inferred type (``int``, ``float``, ``bool``,
``iso_date`` or ``string``), a null count and rate, a distinct count and
min/max bounds.  The report also lists anomalies with exact 1-based physical
line numbers (the line on which a record starts):

* ragged rows, whose field count differs from the header's;
* duplicate header names;
* high-null columns, whose null rate reaches the threshold;
* type-drift rows, whose value does not fit the column's inferred type.

Columns are reported in header order and every anomaly list has a fixed sort
order, so the same input always yields the same report.
"""

from __future__ import annotations

import csv
import datetime
import io
import re
from collections import Counter
from typing import Any

INT = "int"
FLOAT = "float"
BOOL = "bool"
ISO_DATE = "iso_date"
STRING = "string"

# Tie-break order when two types are equally common in a column.
_TYPE_ORDER = (INT, FLOAT, BOOL, ISO_DATE, STRING)

DEFAULT_NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})
DEFAULT_HIGH_NULL_THRESHOLD = 0.5

_SNIFF_DELIMITERS = ",;\t|"
_SNIFF_SAMPLE_CHARS = 8192
_RATE_DIGITS = 6

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_BOOL_VALUES = {"true": True, "false": False}


def classify_value(value: str) -> str:
    """Return the most specific type name for a single non-null value."""
    text = value.strip()
    if _INT_RE.fullmatch(text):
        return INT
    if _FLOAT_RE.fullmatch(text):
        return FLOAT
    if text.lower() in _BOOL_VALUES:
        return BOOL
    if _ISO_DATE_RE.fullmatch(text):
        try:
            datetime.date.fromisoformat(text)
        except ValueError:
            return STRING
        return ISO_DATE
    return STRING


def _fits(kind: str, column_type: str) -> bool:
    if column_type == STRING:
        return True
    return kind == column_type or (kind == INT and column_type == FLOAT)


def _infer_column_type(kinds: Counter[str]) -> str:
    if not kinds:
        return STRING
    if set(kinds) == {INT, FLOAT}:
        return FLOAT
    return min(kinds, key=lambda kind: (-kinds[kind], _TYPE_ORDER.index(kind)))


def _convert(text: str, column_type: str) -> Any:
    if column_type == INT:
        return int(text)
    if column_type == FLOAT:
        return float(text)
    if column_type == BOOL:
        return _BOOL_VALUES[text.lower()]
    return text


def _sniff_delimiter(text: str) -> str:
    try:
        dialect = csv.Sniffer().sniff(
            text[:_SNIFF_SAMPLE_CHARS], delimiters=_SNIFF_DELIMITERS
        )
    except csv.Error:
        return ","
    return dialect.delimiter


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    next_line = 1
    for fields in reader:
        if fields:
            records.append((next_line, fields))
        next_line = reader.line_num + 1
    return records


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    null_tokens: frozenset[str] = DEFAULT_NULL_TOKENS,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a JSON-serializable report.

    ``delimiter`` is sniffed from the text when not given.  A cell is null
    when its stripped, lower-cased value is in ``null_tokens``; cells missing
    from short ragged rows also count as null.  A column is flagged as
    high-null when its null rate is at least ``high_null_threshold``.
    """
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    records = _read_records(text, delimiter)
    report: dict[str, Any] = {
        "dialect": {"delimiter": delimiter},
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

    for line, fields in rows:
        if len(fields) != len(header):
            anomalies["ragged_rows"].append(
                {"line": line, "expected": len(header), "actual": len(fields)}
            )

    for index, name in enumerate(header, start=1):
        cells = [
            (line, fields[index - 1].strip())
            for line, fields in rows
            if index <= len(fields)
        ]
        values = [
            (line, value, classify_value(value))
            for line, value in cells
            if value.lower() not in null_tokens
        ]
        column_type = _infer_column_type(Counter(kind for _, _, kind in values))
        null_count = len(rows) - len(values)
        null_rate = round(null_count / len(rows), _RATE_DIGITS) if rows else 0.0
        bounds = [
            _convert(value, column_type)
            for _, value, kind in values
            if _fits(kind, column_type)
        ]
        report["columns"].append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({value for _, value, _ in values}),
                "min": min(bounds) if bounds else None,
                "max": max(bounds) if bounds else None,
            }
        )
        if rows and null_rate >= high_null_threshold:
            anomalies["high_null_columns"].append(
                {"index": index, "name": name, "null_rate": null_rate}
            )
        anomalies["type_drift"].extend(
            {
                "line": line,
                "index": index,
                "name": name,
                "expected": column_type,
                "actual": kind,
                "value": value,
            }
            for line, value, kind in values
            if not _fits(kind, column_type)
        )

    anomalies["type_drift"].sort(key=lambda drift: (drift["line"], drift["index"]))
    return report
