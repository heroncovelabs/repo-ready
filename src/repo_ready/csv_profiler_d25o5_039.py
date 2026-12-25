"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module.  The first non-blank record is the header; every later non-blank
record is a data row.  Blank lines are skipped but still counted, so every
reported line number is the exact 1-based physical line on which the record
starts (records with quoted newlines span several lines).

Each cell is stripped of surrounding whitespace and classified as one of:

* ``null``: empty or one of :data:`NULL_TOKENS` (case-insensitive).
* ``bool``: ``true`` or ``false`` (case-insensitive).
* ``int``: optional sign followed by digits.
* ``float``: decimal or exponent notation (``nan``/``inf`` are not floats).
* ``iso_date``: a valid calendar date written as ``YYYY-MM-DD``.
* ``string``: anything else.

A column's type is the most common non-null kind, where ``int`` values are
widened to ``float`` when the column also holds floats; ties are broken by the
order of :data:`TYPES`.  A column without non-null values is ``string``.
Non-null cells whose kind differs from the column type are type-drift
anomalies.  ``min``/``max`` are computed over the cells matching the column
type (numbers numerically, everything else by string order).

Short (ragged) rows treat their missing cells as nulls; extra cells are
ignored.  The report contains only JSON-serializable values and columns appear
in header order, so identical input always yields an identical report.
"""

from __future__ import annotations

import csv
import io
import re
from collections import Counter
from datetime import date
from typing import Any

__all__ = ["DELIMITERS", "NULL_TOKENS", "TYPES", "classify_value", "profile_csv"]

# Column types in tie-break order.
TYPES = ("int", "float", "bool", "iso_date", "string")

# Delimiters considered when sniffing the dialect.
DELIMITERS = ",;\t|"

NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def classify_value(value: str) -> str:
    """Return the kind of a single cell: ``null`` or one of :data:`TYPES`."""
    text = value.strip()
    lowered = text.lower()
    if lowered in NULL_TOKENS:
        return "null"
    if lowered in ("true", "false"):
        return "bool"
    if _INT_RE.fullmatch(text):
        return "int"
    if _FLOAT_RE.fullmatch(text):
        return "float"
    if _DATE_RE.fullmatch(text):
        try:
            date.fromisoformat(text)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _sniff_delimiter(text: str) -> str:
    try:
        return csv.Sniffer().sniff(text[:4096], delimiters=DELIMITERS).delimiter
    except csv.Error:
        return ","


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, cells)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    records = []
    start = 1
    for cells in reader:
        if any(cell.strip() for cell in cells):
            records.append((start, cells))
        start = reader.line_num + 1
    return records


def _column_type(kinds: Counter[str]) -> str:
    if not kinds:
        return "string"
    if "float" in kinds:
        kinds = kinds.copy()
        kinds["float"] += kinds.pop("int", 0)
    return max(TYPES, key=lambda t: (kinds.get(t, 0), -TYPES.index(t)))


def _convert(value: str, kind: str) -> Any:
    if kind == "int":
        return int(value)
    if kind == "float":
        return float(value)
    if kind == "bool":
        return value.lower() == "true"
    return value


def _profile_column(
    index: int, name: str, cells: list[tuple[int, str]], row_count: int
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Profile one column given its ``(line, stripped_value)`` cells."""
    classified = [(line, value, classify_value(value)) for line, value in cells]
    non_null = [item for item in classified if item[2] != "null"]
    col_type = _column_type(Counter(kind for _, _, kind in non_null))

    def matches(kind: str) -> bool:
        return kind == col_type or (col_type == "float" and kind == "int")

    typed = [_convert(value, col_type) for _, value, kind in non_null if matches(kind)]
    null_count = row_count - len(non_null)
    profile = {
        "index": index,
        "name": name,
        "type": col_type,
        "null_count": null_count,
        "null_rate": round(null_count / row_count, 4) if row_count else 0.0,
        "distinct_count": len({value for _, value, _ in non_null}),
        "min": min(typed) if typed else None,
        "max": max(typed) if typed else None,
    }
    drift = [
        {
            "line": line,
            "column": name,
            "index": index,
            "expected": col_type,
            "actual": kind,
            "value": value,
        }
        for line, value, kind in non_null
        if not matches(kind)
    ]
    return profile, drift


def profile_csv(
    text: str, *, delimiter: str | None = None, null_threshold: float = 0.5
) -> dict[str, Any]:
    """Profile CSV ``text`` and report its schema and data-quality anomalies.

    ``delimiter`` defaults to one sniffed from :data:`DELIMITERS` (falling back
    to ``,``).  A column is reported as high-null when its null rate is
    strictly greater than ``null_threshold``.
    """
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    records = _read_records(text, delimiter)
    anomalies: dict[str, list[dict[str, Any]]] = {
        "duplicate_headers": [],
        "ragged_rows": [],
        "type_drift": [],
        "high_null_columns": [],
    }
    report: dict[str, Any] = {
        "dialect": {"delimiter": delimiter},
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "anomalies": anomalies,
    }
    if not records:
        return report

    header_line, raw_header = records[0]
    header = [name.strip() for name in raw_header]
    rows = records[1:]
    report["header_line"] = header_line
    report["row_count"] = len(rows)

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header):
        positions.setdefault(name, []).append(index)
    for name, indexes in positions.items():
        if len(indexes) > 1:
            anomalies["duplicate_headers"].append(
                {"line": header_line, "name": name, "indexes": indexes}
            )

    width = len(header)
    for line, cells in rows:
        if len(cells) != width:
            anomalies["ragged_rows"].append(
                {"line": line, "expected": width, "actual": len(cells)}
            )

    drift: list[dict[str, Any]] = []
    for index, name in enumerate(header):
        cells = [
            (line, row[index].strip() if index < len(row) else "") for line, row in rows
        ]
        profile, column_drift = _profile_column(index, name, cells, len(rows))
        report["columns"].append(profile)
        drift.extend(column_drift)
        if profile["null_rate"] > null_threshold:
            anomalies["high_null_columns"].append(
                {"column": name, "index": index, "null_rate": profile["null_rate"]}
            )
    anomalies["type_drift"] = sorted(drift, key=lambda item: (item["line"], item["index"]))
    return report
