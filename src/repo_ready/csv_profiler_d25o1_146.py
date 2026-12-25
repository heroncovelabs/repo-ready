"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module and returns a JSON-serializable report.  The first non-blank record is
the header; blank lines are skipped.  Line numbers are 1-based physical lines
of the input and point at the line where a record starts (a quoted field may
span several lines).

Each non-null cell is classified as one of :data:`TYPES`:

* ``int``: optional sign followed by digits.
* ``float``: decimal or exponent notation (``inf``/``nan`` are not floats).
* ``bool``: ``true`` or ``false`` (case-insensitive).
* ``iso_date``: a valid calendar date written as ``YYYY-MM-DD``.
* ``string``: anything else.

A cell is null when, after stripping whitespace, it is empty or one of
:data:`NULL_TOKENS` (case-insensitive); cells missing from short rows are null
too.  A column's type is the kind matching the most non-null cells, where
``float`` also matches ``int`` cells; ties go to the earlier entry of
:data:`TYPES`.  Columns without non-null cells are ``string``.  ``min``/``max``
are computed over the cells matching the column type.

Anomalies reported:

* ``duplicate_header``: a header name used by more than one column.
* ``ragged_row``: a data row whose field count differs from the header's.
* ``type_drift``: a non-null cell that does not match its column type.
* ``high_null``: a column whose null rate is at least ``null_threshold``.

Output is deterministic: columns keep header order and anomalies are listed
as duplicate headers, then ragged rows and type drift in line order (drift by
column order within a line), then high-null columns in column order.
"""

from __future__ import annotations

import csv
import datetime
import io
import re
from typing import Any

__all__ = ["DELIMITER_CANDIDATES", "NULL_TOKENS", "TYPES", "classify_value", "profile_csv"]

TYPES = ("int", "float", "bool", "iso_date", "string")

NULL_TOKENS = frozenset({"", "null", "none", "na", "n/a"})

# Delimiters considered when none is given; ties go to the earlier candidate.
DELIMITER_CANDIDATES = (",", ";", "\t", "|")

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _is_null(value: str) -> bool:
    return value.strip().lower() in NULL_TOKENS


def classify_value(value: str) -> str:
    """Return the kind of a non-null cell value (one of :data:`TYPES`)."""
    text = value.strip()
    if _INT_RE.fullmatch(text):
        return "int"
    if _FLOAT_RE.fullmatch(text):
        return "float"
    if text.lower() in ("true", "false"):
        return "bool"
    if _DATE_RE.fullmatch(text):
        try:
            datetime.date.fromisoformat(text)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _matches(kind: str, column_type: str) -> bool:
    return kind == column_type or (column_type == "float" and kind == "int")


def _convert(text: str, column_type: str) -> Any:
    if column_type == "int":
        return int(text)
    if column_type == "float":
        return float(text)
    if column_type == "bool":
        return text.lower() == "true"
    return text


def _detect_delimiter(text: str) -> str:
    first_line = next((line for line in text.splitlines() if line.strip()), "")
    counts = [first_line.count(c) for c in DELIMITER_CANDIDATES]
    best = max(counts)
    return DELIMITER_CANDIDATES[counts.index(best)] if best else ","


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    previous_end = 0
    for fields in reader:
        start = previous_end + 1
        previous_end = reader.line_num
        if fields and any(field.strip() for field in fields):
            records.append((start, fields))
    return records


def _profile_column(
    index: int, name: str, cells: list[tuple[int, str]], row_count: int
) -> tuple[dict[str, Any], list[dict[str, Any]], list[int]]:
    """Profile one column given its ``(line, raw_value)`` cells.

    Returns the column profile, its type-drift anomalies and its null lines.
    """
    null_lines = [line for line, value in cells if _is_null(value)]
    values = [(line, value.strip()) for line, value in cells if not _is_null(value)]
    kinds = [classify_value(value) for _, value in values]

    column_type = "string"
    if kinds:
        scores = [sum(_matches(kind, t) for kind in kinds) for t in TYPES]
        column_type = TYPES[scores.index(max(scores))]

    matching = [
        _convert(value, column_type)
        for (_, value), kind in zip(values, kinds)
        if _matches(kind, column_type)
    ]
    drift = [
        {
            "kind": "type_drift",
            "line": line,
            "column": name,
            "index": index,
            "expected": column_type,
            "actual": kind,
            "value": value,
        }
        for (line, value), kind in zip(values, kinds)
        if not _matches(kind, column_type)
    ]
    profile = {
        "index": index,
        "name": name,
        "type": column_type,
        "null_count": len(null_lines),
        "null_rate": round(len(null_lines) / row_count, 4) if row_count else 0.0,
        "distinct_count": len({value for _, value in values}),
        "min": min(matching) if matching else None,
        "max": max(matching) if matching else None,
    }
    return profile, drift, null_lines


def profile_csv(
    text: str, *, delimiter: str | None = None, null_threshold: float = 0.5
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a JSON-serializable report.

    ``delimiter`` defaults to the candidate in :data:`DELIMITER_CANDIDATES`
    occurring most often in the first non-blank line (``,`` if none occur).
    """
    if delimiter is None:
        delimiter = _detect_delimiter(text)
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
    width = len(header)
    report["header_line"] = header_line
    report["row_count"] = len(rows)

    anomalies: list[dict[str, Any]] = []
    for name in dict.fromkeys(header):
        indices = [i for i, other in enumerate(header) if other == name]
        if len(indices) > 1:
            anomalies.append(
                {"kind": "duplicate_header", "line": header_line, "column": name, "indices": indices}
            )

    by_line: dict[int, list[dict[str, Any]]] = {line: [] for line, _ in rows}
    for line, fields in rows:
        if len(fields) != width:
            by_line[line].append(
                {"kind": "ragged_row", "line": line, "expected": width, "actual": len(fields)}
            )

    high_null = []
    for index, name in enumerate(header):
        cells = [(line, fields[index] if index < len(fields) else "") for line, fields in rows]
        profile, drift, null_lines = _profile_column(index, name, cells, len(rows))
        report["columns"].append(profile)
        for item in drift:
            by_line[item["line"]].append(item)
        if rows and profile["null_rate"] >= null_threshold:
            high_null.append(
                {
                    "kind": "high_null",
                    "column": name,
                    "index": index,
                    "null_rate": profile["null_rate"],
                    "lines": null_lines,
                }
            )

    for line, _ in rows:
        anomalies.extend(by_line[line])
    anomalies.extend(high_null)
    report["anomalies"] = anomalies
    return report
