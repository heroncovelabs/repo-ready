"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

:func:`profile_csv` parses CSV text with the stdlib :mod:`csv` module and
returns a plain, JSON-serializable report containing:

* the detected dialect (delimiter and quote character),
* one profile per header column, in header order, with the inferred type
  (``int``, ``float``, ``bool``, ``iso_date`` or ``string``), null count and
  rate, distinct count and min/max bounds,
* data-quality anomalies: ragged rows, duplicate header names, high-null
  columns and type-drift cells.

Line numbers are 1-based physical line numbers of the first line of each
record, so records spanning several lines through quoted newlines are reported
where they start.  Blank lines are skipped and do not count as rows.

A column's type is the most common kind among its non-null values, with
``int`` values widened into ``float`` when the column holds any float.  Ties
resolve to the more general kind.  Non-null values that do not fit the
column's type are reported as type drift; ``string`` columns accept anything.
Min/max bounds are computed over the values that fit the column's type.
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

# Ordered from most specific to most general; used to break count ties.
_TYPE_GENERALITY = (BOOL, INT, FLOAT, ISO_DATE, STRING)

DEFAULT_NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})
DEFAULT_HIGH_NULL_THRESHOLD = 0.5

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_SNIFF_DELIMITERS = ",;\t|"
_SNIFF_SAMPLE_SIZE = 64 * 1024
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_BOOL_VALUES = {"true": True, "false": False}


def classify_value(value: str) -> str:
    """Return the kind of a single non-null, whitespace-stripped cell."""
    if value.lower() in _BOOL_VALUES:
        return BOOL
    if _INT_RE.fullmatch(value):
        return INT
    if _FLOAT_RE.fullmatch(value):
        return FLOAT
    if _ISO_DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return STRING
        return ISO_DATE
    return STRING


def _convert(value: str, column_type: str) -> Any:
    if column_type == INT:
        return int(value)
    if column_type == FLOAT:
        return float(value)
    if column_type == BOOL:
        return _BOOL_VALUES[value.lower()]
    # ISO dates order correctly as strings; strings order lexicographically.
    return value


def _fits(kind: str, column_type: str) -> bool:
    return (
        column_type == STRING
        or kind == column_type
        or (column_type == FLOAT and kind == INT)
    )


def _dominant_type(kind_counts: Counter[str]) -> str | None:
    counts = Counter(kind_counts)
    if FLOAT in counts and INT in counts:
        counts[FLOAT] += counts.pop(INT)
    if not counts:
        return None
    return max(counts, key=lambda kind: (counts[kind], _TYPE_GENERALITY.index(kind)))


def _sniff_delimiter(text: str) -> str:
    try:
        dialect = csv.Sniffer().sniff(text[:_SNIFF_SAMPLE_SIZE], _SNIFF_DELIMITERS)
    except csv.Error:
        return ","
    return dialect.delimiter


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    start_line = 1
    for fields in reader:
        if fields:
            records.append((start_line, fields))
        start_line = reader.line_num + 1
    return records


def _empty_report(delimiter: str) -> dict[str, Any]:
    return {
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


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    null_tokens: frozenset[str] = DEFAULT_NULL_TOKENS,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic JSON-serializable report.

    ``delimiter`` overrides dialect sniffing.  A cell is null when its
    stripped, lower-cased value is in ``null_tokens``; cells missing from short
    rows also count as null.  A column is flagged as high-null when its null
    rate is at least ``high_null_threshold``.
    """
    text = text.removeprefix(_BOM)
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    report = _empty_report(delimiter)
    records = _read_records(text, delimiter)
    if not records:
        return report

    (header_line, header), rows = records[0], records[1:]
    anomalies = report["anomalies"]
    report["header_line"] = header_line
    report["row_count"] = len(rows)

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header):
        positions.setdefault(name, []).append(index)
    anomalies["duplicate_headers"] = [
        {"line": header_line, "name": name, "indices": indices}
        for name, indices in positions.items()
        if len(indices) > 1
    ]

    # Per column: list of (line, stripped value, kind) for non-null cells.
    cells: list[list[tuple[int, str, str]]] = [[] for _ in header]
    null_counts = [0] * len(header)
    for line, fields in rows:
        if len(fields) != len(header):
            anomalies["ragged_rows"].append(
                {"line": line, "expected": len(header), "actual": len(fields)}
            )
        for index in range(len(header)):
            value = fields[index].strip() if index < len(fields) else ""
            if value.lower() in null_tokens:
                null_counts[index] += 1
            else:
                cells[index].append((line, value, classify_value(value)))

    drift = []
    for index, name in enumerate(header):
        column_cells = cells[index]
        column_type = _dominant_type(Counter(kind for _, _, kind in column_cells))
        null_rate = round(null_counts[index] / len(rows), 6) if rows else 0.0
        fitting = []
        for line, value, kind in column_cells:
            if _fits(kind, column_type):
                fitting.append(_convert(value, column_type))
            else:
                drift.append(
                    {
                        "line": line,
                        "index": index,
                        "name": name,
                        "value": value,
                        "expected_type": column_type,
                        "actual_type": kind,
                    }
                )
        report["columns"].append(
            {
                "index": index,
                "name": name,
                "type": column_type or STRING,
                "null_count": null_counts[index],
                "null_rate": null_rate,
                "distinct_count": len({value for _, value, _ in column_cells}),
                "min": min(fitting) if fitting else None,
                "max": max(fitting) if fitting else None,
            }
        )
        if rows and null_rate >= high_null_threshold:
            anomalies["high_null_columns"].append(
                {"index": index, "name": name, "null_rate": null_rate}
            )

    anomalies["type_drift"] = sorted(drift, key=lambda d: (d["line"], d["index"]))
    return report
