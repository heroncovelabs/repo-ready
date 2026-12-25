"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module and returns a JSON-serializable report.  The first non-blank record is
the header; every following non-blank record is a data row.

Dialect: unless ``delimiter`` is given, each candidate in
:data:`DELIMITERS` is tried on the header record and the one producing the
most fields wins (ties go to the earlier candidate; ``,`` if none splits).

Value types, checked in this order on the stripped cell text:

* ``null``: empty or one of :data:`NULL_TOKENS` (case-insensitive).
* ``bool``: ``true`` or ``false`` (case-insensitive).
* ``int``: optional sign followed by digits.
* ``float``: decimal and/or exponent notation (``inf`` is a string).
* ``iso_date``: a valid calendar date written ``YYYY-MM-DD``.
* ``string``: anything else.

A column's type is its most common non-null value type (ties go to the
earlier type in :data:`TYPES`); a column holding both ints and floats is
``float``, and a column with no non-null values is ``string``.  ``min`` and
``max`` cover the values matching the column type.  Short rows count their
missing cells as nulls; extra cells are ignored for profiling.

Anomalies, all with 1-based line numbers into the input text:

* ``duplicate_headers``: header names (stripped) appearing more than once.
* ``ragged_rows``: data rows whose field count differs from the header's.
* ``high_null_columns``: columns whose null rate is at least
  ``null_threshold``, with the lines of their null cells.
* ``type_drift``: cells whose type is incompatible with the column type
  (``int`` cells are compatible with a ``float`` column).

Columns are reported in header order and anomalies in line/column order, so
the same input always yields the same report.
"""

from __future__ import annotations

import csv
import io
import re
from collections import Counter
from datetime import date
from typing import Any

__all__ = ["DELIMITERS", "NULL_TOKENS", "TYPES", "infer_value_type", "profile_csv"]

DELIMITERS = (",", "\t", ";", "|")

NULL_TOKENS = frozenset({"", "na", "n/a", "nan", "null", "none"})

TYPES = ("int", "float", "bool", "iso_date", "string")

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def infer_value_type(value: str) -> str:
    """Return the type of one cell: ``null`` or one of :data:`TYPES`."""
    text = value.strip()
    if text.lower() in NULL_TOKENS:
        return "null"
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


def _convert(text: str, kind: str) -> Any:
    """Convert stripped cell text of type ``kind`` to a comparable JSON value."""
    if kind == "int":
        return int(text)
    if kind == "float":
        return float(text)
    if kind == "bool":
        return text.lower() == "true"
    return text


def _sniff_delimiter(text: str) -> str:
    best, best_fields = ",", 1
    for candidate in DELIMITERS:
        reader = csv.reader(io.StringIO(text, newline=""), delimiter=candidate)
        header = next((row for row in reader if row), [])
        if len(header) > best_fields:
            best, best_fields = candidate, len(header)
    return best


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    previous_end = 0
    for row in reader:
        if row:
            records.append((previous_end + 1, row))
        previous_end = reader.line_num
    return records


def _column_type(counts: Counter[str]) -> str:
    if counts["int"] and counts["float"]:
        counts = counts.copy()
        counts["float"] += counts.pop("int")
    if not counts:
        return "string"
    return max(TYPES, key=lambda kind: (counts[kind], -TYPES.index(kind)))


def _is_compatible(kind: str, column_type: str) -> bool:
    return kind == column_type or (kind == "int" and column_type == "float")


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    null_threshold: float = 0.5,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic JSON-serializable report."""
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    records = _read_records(text, delimiter)
    report: dict[str, Any] = {
        "dialect": {"delimiter": delimiter},
        "header_line": None,
        "row_count": 0,
        "column_count": 0,
        "columns": [],
        "anomalies": {
            "duplicate_headers": [],
            "ragged_rows": [],
            "high_null_columns": [],
            "type_drift": [],
        },
    }
    if not records:
        return report

    header_line, header = records[0]
    rows = records[1:]
    names = [name.strip() for name in header]
    width = len(names)
    anomalies = report["anomalies"]
    report.update(header_line=header_line, row_count=len(rows), column_count=width)

    positions: dict[str, list[int]] = {}
    for position, name in enumerate(names, start=1):
        positions.setdefault(name, []).append(position)
    anomalies["duplicate_headers"] = [
        {"name": name, "line": header_line, "positions": found}
        for name, found in positions.items()
        if len(found) > 1
    ]

    for line, row in rows:
        if len(row) != width:
            anomalies["ragged_rows"].append(
                {"line": line, "expected_fields": width, "actual_fields": len(row)}
            )

    # cells[i] holds (line, stripped text, value type) for column i.
    cells: list[list[tuple[int, str, str]]] = [[] for _ in names]
    for line, row in rows:
        for index in range(width):
            text_value = row[index].strip() if index < len(row) else ""
            cells[index].append((line, text_value, infer_value_type(text_value)))

    drift: list[dict[str, Any]] = []
    for index, name in enumerate(names):
        column_cells = cells[index]
        counts = Counter(kind for _, _, kind in column_cells if kind != "null")
        column_type = _column_type(counts)
        null_lines = [line for line, _, kind in column_cells if kind == "null"]
        null_rate = round(len(null_lines) / len(rows), 6) if rows else 0.0
        values = [
            _convert(text_value, column_type)
            for _, text_value, kind in column_cells
            if kind != "null" and _is_compatible(kind, column_type)
        ]
        report["columns"].append(
            {
                "position": index + 1,
                "name": name,
                "type": column_type,
                "null_count": len(null_lines),
                "null_rate": null_rate,
                "distinct_count": len({t for _, t, kind in column_cells if kind != "null"}),
                "min": min(values) if values else None,
                "max": max(values) if values else None,
            }
        )
        if rows and null_rate >= null_threshold:
            anomalies["high_null_columns"].append(
                {"position": index + 1, "name": name, "null_rate": null_rate, "lines": null_lines}
            )
        drift.extend(
            {
                "line": line,
                "position": index + 1,
                "name": name,
                "value": text_value,
                "expected": column_type,
                "actual": kind,
            }
            for line, text_value, kind in column_cells
            if kind != "null" and not _is_compatible(kind, column_type)
        )
    anomalies["type_drift"] = sorted(drift, key=lambda item: (item["line"], item["position"]))
    return report
