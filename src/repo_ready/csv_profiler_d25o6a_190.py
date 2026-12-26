"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module only.  The first non-blank record is the header; blank lines are
skipped but still counted for line numbers.

Every cell is stripped of surrounding whitespace and classified as one of:

* ``null``: empty or a null token (``null``, ``none``, ``na``, ``n/a``;
  case-insensitive).
* ``bool``: ``true``/``false``/``yes``/``no`` (case-insensitive).
* ``int``: optional sign followed by digits.
* ``float``: a finite decimal or exponent number.
* ``iso_date``: a valid calendar date written ``YYYY-MM-DD``.
* ``string``: anything else.

A column's type is its most common non-null cell type; when both ``int`` and
``float`` cells occur, ints count as floats.  Ties go to the more general type
(``string`` > ``iso_date`` > ``bool`` > ``float`` > ``int``).  A column with no
non-null cells is typed ``string``.  Missing cells of short rows count as nulls;
extra cells of long rows are ignored by the column profiles.

Anomalies (all line numbers are 1-based physical start lines of records):

* ``ragged_rows``: data rows whose cell count differs from the header.
* ``duplicate_headers``: header names used by more than one column.
* ``high_null_columns``: columns whose null rate exceeds the threshold.
* ``type_drift``: non-null cells incompatible with their column's type.

The report is a plain dict of JSON-serializable values whose column entries
follow header order, so identical input always yields an identical report.
"""

from __future__ import annotations

import csv
import datetime
import io
import math
import re
from typing import Any

__all__ = ["DEFAULT_HIGH_NULL_THRESHOLD", "NULL_TOKENS", "classify_value", "profile_csv"]

DEFAULT_HIGH_NULL_THRESHOLD = 0.5
NULL_TOKENS = frozenset({"", "null", "none", "na", "n/a"})

_CANDIDATE_DELIMITERS = ",;\t|"
_TYPE_ORDER = ("int", "float", "bool", "iso_date", "string")
_BOOL_TOKENS = {"true": True, "yes": True, "false": False, "no": False}
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def classify_value(value: str) -> str:
    """Return the cell type of ``value``: ``null`` or one of the column types."""
    text = value.strip()
    lowered = text.lower()
    if lowered in NULL_TOKENS:
        return "null"
    if lowered in _BOOL_TOKENS:
        return "bool"
    if _INT_RE.fullmatch(text):
        return "int"
    if _FLOAT_RE.fullmatch(text) and math.isfinite(float(text)):
        return "float"
    if _DATE_RE.fullmatch(text):
        try:
            datetime.date.fromisoformat(text)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _sniff_delimiter(text: str) -> str:
    try:
        return csv.Sniffer().sniff(text[:4096], delimiters=_CANDIDATE_DELIMITERS).delimiter
    except csv.Error:
        return ","


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, cells)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    previous_line = 0
    for row in reader:
        start_line = previous_line + 1
        previous_line = reader.line_num
        if row:
            records.append((start_line, row))
    return records


def _column_type(type_counts: dict[str, int]) -> str:
    counts = dict(type_counts)
    if "int" in counts and "float" in counts:
        counts["float"] += counts.pop("int")
    if not counts:
        return "string"
    return max(counts, key=lambda name: (counts[name], _TYPE_ORDER.index(name)))


def _compatible(cell_type: str, column_type: str) -> bool:
    return cell_type == column_type or (cell_type == "int" and column_type == "float")


def _bound_value(text: str, column_type: str) -> Any:
    if column_type == "int":
        return int(text)
    if column_type == "float":
        return float(text)
    if column_type == "bool":
        return _BOOL_TOKENS[text.lower()]
    return text


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic JSON-serializable report.

    ``delimiter`` defaults to the one sniffed among ``, ; TAB |`` (falling back
    to ``,``).  A column is flagged as high-null when its null rate is strictly
    greater than ``high_null_threshold``.
    """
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

    header_line, header_cells = records[0]
    rows = records[1:]
    names = [cell.strip() for cell in header_cells]
    anomalies = report["anomalies"]
    report["header_line"] = header_line
    report["row_count"] = len(rows)

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(names):
        positions.setdefault(name, []).append(index)
    for name, indexes in positions.items():
        if len(indexes) > 1:
            anomalies["duplicate_headers"].append(
                {"name": name, "line": header_line, "indexes": indexes}
            )

    for line, cells in rows:
        if len(cells) != len(names):
            anomalies["ragged_rows"].append(
                {"line": line, "expected": len(names), "actual": len(cells)}
            )

    for index, name in enumerate(names):
        cells = [
            (line, row[index].strip() if index < len(row) else "") for line, row in rows
        ]
        typed = [(line, value, classify_value(value)) for line, value in cells]
        non_null = [entry for entry in typed if entry[2] != "null"]
        null_lines = [line for line, _, cell_type in typed if cell_type == "null"]

        type_counts: dict[str, int] = {}
        for _, _, cell_type in non_null:
            type_counts[cell_type] = type_counts.get(cell_type, 0) + 1
        column_type = _column_type(type_counts)

        bounds = [
            _bound_value(value, column_type)
            for _, value, cell_type in non_null
            if _compatible(cell_type, column_type)
        ]
        null_rate = round(len(null_lines) / len(rows), 6) if rows else 0.0

        report["columns"].append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "type_counts": {t: type_counts[t] for t in _TYPE_ORDER if t in type_counts},
                "null_count": len(null_lines),
                "null_rate": null_rate,
                "distinct_count": len({value for _, value, _ in non_null}),
                "min": min(bounds) if bounds else None,
                "max": max(bounds) if bounds else None,
            }
        )

        if null_rate > high_null_threshold:
            anomalies["high_null_columns"].append(
                {"index": index, "name": name, "null_rate": null_rate, "null_lines": null_lines}
            )
        for line, value, cell_type in non_null:
            if not _compatible(cell_type, column_type):
                anomalies["type_drift"].append(
                    {
                        "line": line,
                        "index": index,
                        "name": name,
                        "expected": column_type,
                        "actual": cell_type,
                        "value": value,
                    }
                )

    anomalies["type_drift"].sort(key=lambda item: (item["line"], item["index"]))
    return report
