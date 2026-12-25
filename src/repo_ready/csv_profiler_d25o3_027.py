"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module.  The first non-blank record is the header; every later non-blank
record is a data row.  Blank lines are skipped but still counted, so every
reported line number is the exact 1-based physical line on which a record
starts (quoted fields may span several lines).

Each non-null cell is classified as one of :data:`TYPES`:

* ``bool``: ``true`` or ``false`` (case-insensitive).
* ``int``: optional sign followed by digits.
* ``float``: a finite decimal number, optionally with an exponent.
* ``iso_date``: a valid ``YYYY-MM-DD`` calendar date.
* ``string``: anything else.

A cell is null when its stripped, lower-cased text is in :data:`NULL_TOKENS`;
cells missing from short rows also count as null.  A column's type is the
most common cell type, where ``int`` cells count towards ``float`` when the
column holds both; ties go to the earlier entry of :data:`TYPES`.  A column
without non-null cells is typed ``string``.  ``min``/``max`` are computed over
the cells matching the column type; ``distinct`` counts distinct non-null
cell values.

Anomalies, reported in a deterministic order:

* ``duplicate_header``: a header name used by more than one column.
* ``ragged_row``: a data row whose cell count differs from the header's.
* ``high_null``: a column whose null rate is at least ``null_threshold``.
* ``type_drift``: a non-null cell whose type does not match its column type.

The report is built from plain dicts, lists, strings and numbers, so it is
JSON-serializable, and columns appear in header order.
"""

from __future__ import annotations

import csv
import io
import re
from collections import Counter
from datetime import date
from typing import Any

__all__ = ["CANDIDATE_DELIMITERS", "NULL_TOKENS", "TYPES", "classify_value", "profile_csv"]

# Cell types in tie-breaking precedence order.
TYPES = ("int", "float", "bool", "iso_date", "string")

NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})

CANDIDATE_DELIMITERS = ",;\t|"

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _is_null(value: str) -> bool:
    return value.strip().lower() in NULL_TOKENS


def classify_value(value: str) -> str:
    """Return the type name of a non-null cell value."""
    text = value.strip()
    if text.lower() in ("true", "false"):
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


def _parse(text: str, kind: str) -> Any:
    """Convert a cell to a JSON-serializable, comparable value of ``kind``."""
    text = text.strip()
    if kind == "int":
        return int(text)
    if kind == "float":
        return float(text)
    if kind == "bool":
        return text.lower() == "true"
    # ISO dates compare correctly as strings, and so do plain strings.
    return text


def _matches(cell_type: str, column_type: str) -> bool:
    return cell_type == column_type or (cell_type, column_type) == ("int", "float")


def _infer_type(counts: Counter[str]) -> str:
    if not counts:
        return "string"
    votes = Counter(counts)
    if votes["int"] and votes["float"]:
        votes["float"] += votes.pop("int")
    return max(TYPES, key=lambda kind: (votes[kind], -TYPES.index(kind)))


def _sniff_delimiter(text: str) -> str:
    try:
        return csv.Sniffer().sniff(text[:4096], delimiters=CANDIDATE_DELIMITERS).delimiter
    except csv.Error:
        return ","


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, cells)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    records = []
    previous_end = 0
    for row in reader:
        start = previous_end + 1
        previous_end = reader.line_num
        if row:
            records.append((start, row))
    return records


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    null_threshold: float = 0.5,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a JSON-serializable report.

    ``delimiter`` defaults to the one sniffed from :data:`CANDIDATE_DELIMITERS`
    (falling back to ``,``).  Columns whose null rate is at least
    ``null_threshold`` are reported as ``high_null``.
    """
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    records = _read_records(text, delimiter)
    report: dict[str, Any] = {
        "dialect": {"delimiter": delimiter},
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "anomalies": [],
    }
    if not records:
        return report

    header_line, raw_header = records[0]
    header = [name.strip() for name in raw_header]
    rows = records[1:]
    report["header_line"] = header_line
    report["row_count"] = len(rows)
    anomalies: list[dict[str, Any]] = report["anomalies"]

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header):
        positions.setdefault(name, []).append(index)
    for name, indices in positions.items():
        if len(indices) > 1:
            anomalies.append(
                {"kind": "duplicate_header", "line": header_line, "column": name, "indices": indices}
            )

    for line, row in rows:
        if len(row) != len(header):
            anomalies.append(
                {"kind": "ragged_row", "line": line, "expected": len(header), "actual": len(row)}
            )

    for index, name in enumerate(header):
        cells = [(line, row[index] if index < len(row) else "") for line, row in rows]
        null_lines = [line for line, value in cells if _is_null(value)]
        typed = [(line, value, classify_value(value)) for line, value in cells if not _is_null(value)]
        column_type = _infer_type(Counter(kind for _, _, kind in typed))
        values = [_parse(value, column_type) for _, value, kind in typed if _matches(kind, column_type)]
        null_rate = round(len(null_lines) / len(rows), 4) if rows else 0.0

        report["columns"].append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "null_count": len(null_lines),
                "null_rate": null_rate,
                "distinct": len({value.strip() for _, value, _ in typed}),
                "min": min(values) if values else None,
                "max": max(values) if values else None,
            }
        )

        if rows and null_rate >= null_threshold:
            anomalies.append(
                {
                    "kind": "high_null",
                    "column": name,
                    "index": index,
                    "null_rate": null_rate,
                    "lines": null_lines,
                }
            )
        for line, value, kind in typed:
            if not _matches(kind, column_type):
                anomalies.append(
                    {
                        "kind": "type_drift",
                        "line": line,
                        "column": name,
                        "index": index,
                        "expected": column_type,
                        "actual": kind,
                        "value": value,
                    }
                )
    return report
