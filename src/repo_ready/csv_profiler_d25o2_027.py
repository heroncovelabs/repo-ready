"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

``profile_csv`` reads CSV text with the standard library :mod:`csv` module,
treats the first non-blank record as the header and returns a
JSON-serializable report:

* ``dialect``: the delimiter and quote character used to parse the text
  (sniffed from a fixed candidate set unless a delimiter is given).
* ``columns``: one entry per header cell, in header order, with the inferred
  type (``int``, ``float``, ``bool``, ``iso_date`` or ``string``), null count
  and rate, distinct non-null value count and ``min``/``max`` bounds.
* ``anomalies``: ragged rows, duplicate header names, high-null columns and
  type-drift cells, each tagged with the exact 1-based physical line number
  where the offending record starts.

A column's type is the most common kind among its non-null values; ``int``
values are folded into ``float`` when both appear.  Cells whose kind does not
fit the column type are reported as type drift.  Blank lines are skipped.
Identical input always yields an identical report.
"""

from __future__ import annotations

import csv
import io
import re
from collections import Counter
from datetime import date
from typing import Any

__all__ = [
    "DEFAULT_HIGH_NULL_THRESHOLD",
    "NULL_TOKENS",
    "TYPE_ORDER",
    "classify_value",
    "profile_csv",
]

DEFAULT_HIGH_NULL_THRESHOLD = 0.5
NULL_TOKENS = frozenset({"", "na", "n/a", "nan", "null", "none"})
TYPE_ORDER = ("int", "float", "bool", "iso_date", "string")
SNIFF_DELIMITERS = ",;\t|"
SNIFF_LINES = 20

_BOM = chr(0xFEFF)
_BOOL_VALUES = {"true": True, "false": False}
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def classify_value(value: str) -> str | None:
    """Return the kind of a single cell, or ``None`` if it is a null token."""
    text = value.strip()
    lowered = text.lower()
    if lowered in NULL_TOKENS:
        return None
    if lowered in _BOOL_VALUES:
        return "bool"
    if _INT_RE.fullmatch(text):
        return "int"
    if _FLOAT_RE.fullmatch(text):
        return "float"
    if _ISO_DATE_RE.fullmatch(text):
        try:
            date.fromisoformat(text)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _fits(kind: str, column_type: str) -> bool:
    return kind == column_type or column_type == "string" or (kind == "int" and column_type == "float")


def _convert(text: str, column_type: str) -> Any:
    if column_type == "int":
        return int(text)
    if column_type == "float":
        return float(text)
    if column_type == "bool":
        return _BOOL_VALUES[text.lower()]
    return text


def _infer_type(kinds: Counter[str]) -> str:
    counts = dict(kinds)
    if "int" in counts and "float" in counts:
        counts["float"] += counts.pop("int")
    if not counts:
        return "string"
    return max(counts, key=lambda kind: (counts[kind], -TYPE_ORDER.index(kind)))


def _sniff_delimiter(text: str) -> str:
    sample = "".join(io.StringIO(text, newline="").readlines()[:SNIFF_LINES])
    try:
        return csv.Sniffer().sniff(sample, delimiters=SNIFF_DELIMITERS).delimiter
    except csv.Error:
        return ","


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, cells)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, quotechar='"')
    records = []
    previous_line = 0
    for cells in reader:
        start_line = previous_line + 1
        previous_line = reader.line_num
        if cells and any(cell.strip() for cell in cells):
            records.append((start_line, cells))
    return records


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and detect data-quality anomalies.

    ``high_null_threshold`` is the null rate (inclusive) at which a column is
    flagged as high-null.  Missing cells of short ragged rows count as nulls;
    extra cells of long rows are ignored for column statistics.
    """
    if not 0.0 <= high_null_threshold <= 1.0:
        raise ValueError("high_null_threshold must be between 0 and 1")
    text = text.removeprefix(_BOM)
    if delimiter is None:
        delimiter = _sniff_delimiter(text)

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
    width = len(header)
    anomalies = report["anomalies"]
    report["header_line"] = header_line
    report["row_count"] = len(rows)

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header, start=1):
        positions.setdefault(name.strip(), []).append(index)
    for name, indexes in positions.items():
        if len(indexes) > 1:
            anomalies["duplicate_headers"].append({"name": name, "line": header_line, "columns": indexes})

    for line, cells in rows:
        if len(cells) != width:
            anomalies["ragged_rows"].append({"line": line, "expected": width, "actual": len(cells)})

    drift = []
    for index, name in enumerate(header):
        cells = [(line, row[index].strip() if index < len(row) else "") for line, row in rows]
        kinds = [(line, value, classify_value(value)) for line, value in cells]
        present = [(line, value, kind) for line, value, kind in kinds if kind is not None]
        column_type = _infer_type(Counter(kind for _, _, kind in present))
        fitting = [_convert(value, column_type) for _, value, kind in present if _fits(kind, column_type)]
        null_count = len(kinds) - len(present)
        null_rate = round(null_count / len(rows), 6) if rows else 0.0

        report["columns"].append(
            {
                "index": index + 1,
                "name": name,
                "type": column_type,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({value for _, value, _ in present}),
                "min": min(fitting) if fitting else None,
                "max": max(fitting) if fitting else None,
            }
        )
        if rows and null_rate >= high_null_threshold:
            anomalies["high_null_columns"].append({"index": index + 1, "name": name, "null_rate": null_rate})
        for line, value, kind in present:
            if not _fits(kind, column_type):
                drift.append(
                    {
                        "line": line,
                        "index": index + 1,
                        "column": name,
                        "expected": column_type,
                        "actual": kind,
                        "value": value,
                    }
                )

    anomalies["type_drift"] = sorted(drift, key=lambda item: (item["line"], item["index"]))
    return report
