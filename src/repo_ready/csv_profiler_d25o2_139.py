"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

``profile_csv`` parses CSV text with the standard library :mod:`csv` module,
sniffs the delimiter (unless one is given), treats the first non-blank record
as the header and profiles every column in header order:

* ``type`` -- one of ``int``, ``float``, ``bool``, ``iso_date`` or ``string``;
* ``null_count`` / ``null_rate`` -- cells that are empty or a null token
  (``NA``, ``N/A``, ``null``, ``none``; case-insensitive), including cells
  missing from short rows;
* ``distinct_count`` -- distinct non-null values (whitespace-stripped);
* ``min`` / ``max`` -- bounds over the values that conform to ``type``.

A column's type is the most common kind among its non-null values, where
``int`` values count as ``float`` once any float is present.  A tie between
different kinds, or a column without values, yields ``string``.  Non-null
values in a non-string column that do not conform to its type are reported
as type drift.

Anomalies carry exact 1-based physical line numbers (the line on which a
record starts, so quoted multi-line fields and blank lines are accounted
for).  The report holds only lists, dicts, strings, numbers, booleans and
``None``, so it is JSON-serializable, and identical input always yields an
identical report.
"""

from __future__ import annotations

import csv
import io
import json
import math
import re
from collections import Counter
from datetime import date
from typing import Any

__all__ = [
    "CANDIDATE_DELIMITERS",
    "DEFAULT_HIGH_NULL_THRESHOLD",
    "NULL_TOKENS",
    "classify_value",
    "profile_csv",
    "render_json",
]

CANDIDATE_DELIMITERS = ",;\t|"
DEFAULT_HIGH_NULL_THRESHOLD = 0.5
NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})
SNIFF_SAMPLE_SIZE = 8192

_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?$")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_BOOL_VALUES = {"true": True, "false": False}


def classify_value(value: str) -> str | None:
    """Return the kind of a single cell, or ``None`` if it is null."""
    text = value.strip()
    if text.lower() in NULL_TOKENS:
        return None
    if text.lower() in _BOOL_VALUES:
        return "bool"
    if _INT_RE.match(text):
        return "int"
    if _FLOAT_RE.match(text) and math.isfinite(float(text)):
        return "float"
    if _ISO_DATE_RE.match(text):
        try:
            date.fromisoformat(text)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _conforms(kind: str, column_type: str) -> bool:
    if column_type == "string":
        return True
    return kind == column_type or (kind == "int" and column_type == "float")


def _infer_type(kinds: list[str]) -> str:
    counts = Counter(kinds)
    if "float" in counts and "int" in counts:
        counts["float"] += counts.pop("int")
    if not counts:
        return "string"
    ranked = counts.most_common()
    if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
        return "string"
    return ranked[0][0]


def _convert(text: str, column_type: str) -> Any:
    if column_type == "int":
        return int(text)
    if column_type == "float":
        return float(text)
    if column_type == "bool":
        return _BOOL_VALUES[text.lower()]
    return text


def _sniff_delimiter(text: str) -> str:
    try:
        dialect = csv.Sniffer().sniff(text[:SNIFF_SAMPLE_SIZE], delimiters=CANDIDATE_DELIMITERS)
    except csv.Error:
        return ","
    return dialect.delimiter


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    records = []
    start_line = 1
    for row in reader:
        if row:
            records.append((start_line, row))
        start_line = reader.line_num + 1
    return records


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a JSON-serializable report.

    Columns whose null rate is at least ``high_null_threshold`` are reported
    as high-null (only when there is at least one data row).
    """
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    records = _read_records(text, delimiter)
    header_line, header = records[0] if records else (0, [])
    rows = records[1:]
    width = len(header)

    ragged_rows = [
        {"line": line, "expected": width, "actual": len(row)}
        for line, row in rows
        if len(row) != width
    ]

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header, start=1):
        positions.setdefault(name, []).append(index)
    duplicate_headers = [
        {"name": name, "line": header_line, "columns": indexes}
        for name, indexes in positions.items()
        if len(indexes) > 1
    ]

    columns = []
    high_null_columns = []
    type_drift = []
    for index, name in enumerate(header, start=1):
        cells = [(line, row[index - 1].strip() if index <= len(row) else "") for line, row in rows]
        values = [(line, cell, kind) for line, cell in cells if (kind := classify_value(cell))]
        column_type = _infer_type([kind for _, _, kind in values])

        conforming = []
        for line, cell, kind in values:
            if _conforms(kind, column_type):
                conforming.append(_convert(cell, column_type))
            else:
                type_drift.append(
                    {
                        "line": line,
                        "column": index,
                        "name": name,
                        "expected": column_type,
                        "actual": kind,
                        "value": cell,
                    }
                )

        null_count = len(cells) - len(values)
        null_rate = round(null_count / len(cells), 4) if cells else 0.0
        columns.append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({cell for _, cell, _ in values}),
                "min": min(conforming) if conforming else None,
                "max": max(conforming) if conforming else None,
            }
        )
        if cells and null_rate >= high_null_threshold:
            high_null_columns.append({"column": index, "name": name, "null_rate": null_rate})

    type_drift.sort(key=lambda item: (item["line"], item["column"]))
    return {
        "dialect": {"delimiter": delimiter},
        "header": list(header),
        "row_count": len(rows),
        "columns": columns,
        "anomalies": {
            "ragged_rows": ragged_rows,
            "duplicate_headers": duplicate_headers,
            "high_null_columns": high_null_columns,
            "type_drift": type_drift,
        },
    }


def render_json(report: dict[str, Any]) -> str:
    """Render a profile report as stable, indented JSON."""
    return json.dumps(report, indent=2, ensure_ascii=False) + "\n"
