"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

``profile_csv`` parses CSV text with the standard library :mod:`csv` module,
treats the first non-blank record as the header and returns a JSON-serializable
report containing:

* the detected dialect (delimiter and quote character);
* one profile per column, in header order, with the inferred type (``int``,
  ``float``, ``bool``, ``iso_date`` or ``string``), null count and rate,
  distinct count and min/max bounds;
* anomalies: ragged rows, duplicate header names, high-null columns and
  type-drift cells.

Every line number is the 1-based physical line on which the record starts, so
records spanning several lines (quoted newlines) point at their first line.
Identical input always yields an identical report.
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
    "CANDIDATE_DELIMITERS",
    "DEFAULT_HIGH_NULL_THRESHOLD",
    "NULL_TOKENS",
    "TYPES",
    "classify_value",
    "profile_csv",
]

TYPES = ("int", "float", "bool", "iso_date", "string")
CANDIDATE_DELIMITERS = ",;\t|"
DEFAULT_HIGH_NULL_THRESHOLD = 0.5
NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})
_BOOL_TOKENS = frozenset({"true", "false", "yes", "no"})
_TRUE_TOKENS = frozenset({"true", "yes"})
_INT_RE = re.compile(r"[+-]?\d+")
_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
# Ties between equally common types go to the more general type.
_TIE_ORDER = ("string", "float", "int", "iso_date", "bool")
_RATE_DIGITS = 6
_BOM = chr(0xFEFF)


def _is_null(value: str) -> bool:
    return value.lower() in NULL_TOKENS


def classify_value(value: str) -> str | None:
    """Return the type of a single cell, or ``None`` when it is null."""
    value = value.strip()
    if _is_null(value):
        return None
    if value.lower() in _BOOL_TOKENS:
        return "bool"
    if _INT_RE.fullmatch(value):
        return "int"
    if _ISO_DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    try:
        number = float(value)
    except ValueError:
        return "string"
    return "float" if math.isfinite(number) else "string"


def _compatible(value_type: str, column_type: str) -> bool:
    if column_type == "string" or value_type == column_type:
        return True
    return column_type == "float" and value_type == "int"


def _convert(value: str, column_type: str) -> Any:
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return value.lower() in _TRUE_TOKENS
    # ISO dates and strings both order correctly as text.
    return value


def _infer_type(type_counts: Counter[str]) -> str:
    if not type_counts:
        return "string"
    counts = Counter(type_counts)
    if "float" in counts and "int" in counts:
        counts["float"] += counts.pop("int")
    return min(counts, key=lambda name: (-counts[name], _TIE_ORDER.index(name)))


def _detect_delimiter(text: str) -> str:
    sample = "\n".join(text.splitlines()[:20])
    try:
        return csv.Sniffer().sniff(sample, delimiters=CANDIDATE_DELIMITERS).delimiter
    except csv.Error:
        return ","


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, quotechar='"')
    records = []
    previous_end = 0
    for fields in reader:
        if fields:
            records.append((previous_end + 1, fields))
        previous_end = reader.line_num
    return records


def _empty_report(delimiter: str) -> dict[str, Any]:
    return {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header_line": None,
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


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic JSON-serializable report.

    ``delimiter`` defaults to one sniffed from :data:`CANDIDATE_DELIMITERS`
    (falling back to ``","``).  A column is reported as high-null when its
    null rate is at least ``high_null_threshold``.  Cells missing from short
    rows count as nulls; extra cells in long rows are ignored.
    """
    if not 0.0 <= high_null_threshold <= 1.0:
        raise ValueError("high_null_threshold must be between 0 and 1")
    text = text.removeprefix(_BOM)
    if delimiter is None:
        delimiter = _detect_delimiter(text)
    report = _empty_report(delimiter)
    records = _read_records(text, delimiter)
    if not records:
        return report

    header_line, header = records[0]
    rows = records[1:]
    names = [name.strip() for name in header]
    width = len(names)
    anomalies = report["anomalies"]
    report.update(header_line=header_line, row_count=len(rows), column_count=width)

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(names):
        positions.setdefault(name, []).append(index)
    anomalies["duplicate_headers"] = [
        {"name": name, "line": header_line, "columns": indices}
        for name, indices in positions.items()
        if len(indices) > 1
    ]

    cells: list[list[tuple[int, str, str | None]]] = [[] for _ in range(width)]
    for line, fields in rows:
        if len(fields) != width:
            anomalies["ragged_rows"].append(
                {"line": line, "expected": width, "actual": len(fields)}
            )
        for index in range(min(width, len(fields))):
            value = fields[index].strip()
            cells[index].append((line, value, classify_value(value)))

    for index, name in enumerate(names):
        present = [cell for cell in cells[index] if cell[2] is not None]
        null_count = len(rows) - len(present)
        null_rate = round(null_count / len(rows), _RATE_DIGITS) if rows else 0.0
        column_type = _infer_type(Counter(cell[2] for cell in present))
        valid = []
        for line, value, value_type in present:
            if _compatible(value_type, column_type):
                valid.append(_convert(value, column_type))
            else:
                anomalies["type_drift"].append(
                    {
                        "line": line,
                        "column": name,
                        "index": index,
                        "value": value,
                        "expected": column_type,
                        "actual": value_type,
                    }
                )
        report["columns"].append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({cell[1] for cell in present}),
                "min": min(valid) if valid else None,
                "max": max(valid) if valid else None,
            }
        )
        if rows and null_rate >= high_null_threshold:
            anomalies["high_null_columns"].append(
                {"column": name, "index": index, "null_rate": null_rate}
            )

    anomalies["type_drift"].sort(key=lambda item: (item["line"], item["index"]))
    return report
