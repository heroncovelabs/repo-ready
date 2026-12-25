"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

``profile_csv`` reads CSV text with the stdlib :mod:`csv` module, treats the
first non-blank record as the header and profiles every column: inferred type
(``int``, ``float``, ``bool``, ``iso_date`` or ``string``), null count and
rate, distinct non-null count and min/max bounds.  It also reports anomalies:

* ragged rows whose cell count differs from the header;
* duplicate header names;
* columns whose null rate reaches ``high_null_threshold``;
* type-drift cells whose value does not match the column's inferred type.

Line numbers are 1-based physical lines of the input and point at the line on
which a record starts (records with quoted newlines span several lines).
Blank lines are skipped.  Cells missing from short rows count as nulls and
extra cells of long rows are ignored for profiling.

The column type is the most common kind among non-null cells, with ``int``
cells folded into ``float`` when both occur; ties resolve to ``string``.
Type drift is only reported for non-``string`` columns.  The report contains
only JSON-serializable values, columns are listed in header order and anomaly
lists are sorted, so identical input always yields an identical report.
"""

from __future__ import annotations

import csv
import io
import json
import re
from datetime import date
from typing import Any

__all__ = [
    "DEFAULT_HIGH_NULL_THRESHOLD",
    "NULL_TOKENS",
    "TYPE_NAMES",
    "classify_value",
    "profile_csv",
    "render_json",
]

TYPE_NAMES = ("int", "float", "bool", "iso_date", "string")
NULL_TOKENS = frozenset({"", "null", "none", "na", "n/a"})
DEFAULT_HIGH_NULL_THRESHOLD = 0.5
SNIFF_DELIMITERS = ",;\t|"
SNIFF_SAMPLE_SIZE = 65536

_TRUE_TOKENS = frozenset({"true", "yes"})
_FALSE_TOKENS = frozenset({"false", "no"})
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def classify_value(raw: str) -> str | None:
    """Return the type name of a single cell, or ``None`` if it is null."""
    value = raw.strip()
    lowered = value.lower()
    if lowered in NULL_TOKENS:
        return None
    if lowered in _TRUE_TOKENS or lowered in _FALSE_TOKENS:
        return "bool"
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value):
        return "float"
    if _ISO_DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _convert(value: str, type_name: str) -> Any:
    if type_name == "int":
        return int(value)
    if type_name == "float":
        return float(value)
    if type_name == "bool":
        return value.lower() in _TRUE_TOKENS
    # ISO dates order correctly as strings, so they stay as text.
    return value


def _is_compatible(kind: str, column_type: str) -> bool:
    return kind == column_type or column_type == "string" or (kind == "int" and column_type == "float")


def _infer_type(kinds: list[str]) -> str:
    counts = {name: kinds.count(name) for name in TYPE_NAMES}
    if counts["int"] and counts["float"]:
        counts["float"] += counts["int"]
        counts["int"] = 0
    best = max(counts.values())
    if best == 0:
        return "string"
    winners = [name for name in TYPE_NAMES if counts[name] == best]
    return winners[0] if len(winners) == 1 else "string"


def _sniff_delimiter(text: str) -> str:
    try:
        return csv.Sniffer().sniff(text[:SNIFF_SAMPLE_SIZE], delimiters=SNIFF_DELIMITERS).delimiter
    except csv.Error:
        return ","


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, cells)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    records = []
    previous_end = 0
    for row in reader:
        start_line = previous_end + 1
        previous_end = reader.line_num
        if row:
            records.append((start_line, row))
    return records


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a JSON-serializable report.

    ``delimiter`` defaults to one sniffed from ``,;\\t|`` (falling back to a
    comma).  A column is flagged as high-null when its null rate is at least
    ``high_null_threshold``.
    """
    if not 0.0 <= high_null_threshold <= 1.0:
        raise ValueError("high_null_threshold must be between 0 and 1")
    if delimiter is None:
        delimiter = _sniff_delimiter(text)

    records = _read_records(text, delimiter)
    report: dict[str, Any] = {
        "dialect": {"delimiter": delimiter, "header_line": None},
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

    header_line, raw_header = records[0]
    header = [name.strip() for name in raw_header]
    rows = records[1:]
    anomalies = report["anomalies"]
    report["dialect"]["header_line"] = header_line
    report["row_count"] = len(rows)
    report["column_count"] = len(header)

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header, start=1):
        positions.setdefault(name, []).append(index)
    anomalies["duplicate_headers"] = [
        {"name": name, "line": header_line, "columns": indexes}
        for name, indexes in positions.items()
        if len(indexes) > 1
    ]

    for line, cells in rows:
        if len(cells) != len(header):
            anomalies["ragged_rows"].append({"line": line, "expected": len(header), "actual": len(cells)})

    for index, name in enumerate(header, start=1):
        cells = [(line, row[index - 1].strip()) for line, row in rows if index <= len(row)]
        typed = [(line, value, kind) for line, value in cells if (kind := classify_value(value)) is not None]
        column_type = _infer_type([kind for _, _, kind in typed])
        null_count = len(rows) - len(typed)
        null_rate = round(null_count / len(rows), 6) if rows else 0.0

        bounds = [_convert(value, column_type) for _, value, kind in typed if _is_compatible(kind, column_type)]
        report["columns"].append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({value for _, value, _ in typed}),
                "min": min(bounds) if bounds else None,
                "max": max(bounds) if bounds else None,
            }
        )
        if rows and null_rate >= high_null_threshold:
            anomalies["high_null_columns"].append({"index": index, "name": name, "null_rate": null_rate})
        for line, value, kind in typed:
            if not _is_compatible(kind, column_type):
                anomalies["type_drift"].append(
                    {
                        "line": line,
                        "index": index,
                        "column": name,
                        "expected": column_type,
                        "actual": kind,
                        "value": value,
                    }
                )

    anomalies["type_drift"].sort(key=lambda item: (item["line"], item["index"]))
    return report


def render_json(report: dict[str, Any]) -> str:
    """Serialize a report as stable, indented JSON."""
    return json.dumps(report, indent=2, sort_keys=True)
