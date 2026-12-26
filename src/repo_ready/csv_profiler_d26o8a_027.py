"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the stdlib :mod:`csv` module and
returns a plain ``dict`` report that is JSON-serializable and deterministic:
columns appear in header order and every anomaly list is sorted.

Per column the report gives the inferred type (``int``, ``float``, ``bool``,
``iso_date`` or ``string``), null count and rate, distinct non-null value
count and the min/max bounds of the values that fit the inferred type.

Detected anomalies, each carrying exact 1-based physical line numbers where
they apply (a quoted field spanning lines is reported at its record's first
line):

* ``ragged_rows`` - data rows whose cell count differs from the header's;
* ``duplicate_headers`` - header names that occur more than once;
* ``high_null_columns`` - columns whose null rate exceeds a threshold;
* ``type_drift`` - non-null cells that do not fit their column's type.
"""

from __future__ import annotations

import csv
import io
import re
from collections import Counter
from datetime import date
from typing import Any

TYPE_ORDER = ("int", "float", "bool", "iso_date", "string")
NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})
CANDIDATE_DELIMITERS = (",", "\t", ";", "|")
DEFAULT_HIGH_NULL_THRESHOLD = 0.5

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_BOOL_VALUES = {"true": True, "false": False}


def is_null(value: str) -> bool:
    """Return True when ``value`` is empty or a recognised null token."""
    return value.strip().lower() in NULL_TOKENS


def infer_value_type(value: str) -> str:
    """Return the narrowest type name for a single non-null cell value."""
    text = value.strip()
    if _INT_RE.fullmatch(text):
        return "int"
    if _FLOAT_RE.fullmatch(text):
        return "float"
    if text.lower() in _BOOL_VALUES:
        return "bool"
    if _ISO_DATE_RE.fullmatch(text):
        try:
            date.fromisoformat(text)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def detect_delimiter(text: str) -> str:
    """Pick the candidate delimiter occurring most often on the first line.

    Ties go to the earlier candidate in :data:`CANDIDATE_DELIMITERS`; a line
    with no candidate at all yields ``","``.
    """
    first_line = next((line for line in text.splitlines() if line.strip()), "")
    counts = [first_line.count(candidate) for candidate in CANDIDATE_DELIMITERS]
    best = max(range(len(counts)), key=lambda i: (counts[i], -i))
    return CANDIDATE_DELIMITERS[best] if counts[best] else ","


def _fits(value_type: str, column_type: str) -> bool:
    return value_type == column_type or (
        value_type == "int" and column_type == "float"
    )


def _dominant_type(type_counts: Counter[str]) -> str:
    """Return the most common type, folding ints into floats when mixed.

    Ties go to the earlier type in :data:`TYPE_ORDER`; a column without any
    non-null value is typed ``string``.
    """
    counts = Counter(type_counts)
    if counts["float"]:
        counts["float"] += counts.pop("int", 0)
    candidates = [name for name in TYPE_ORDER if counts[name]]
    if not candidates:
        return "string"
    return max(candidates, key=lambda name: (counts[name], -TYPE_ORDER.index(name)))


def _convert(value: str, column_type: str) -> Any:
    text = value.strip()
    if column_type == "int":
        return int(text)
    if column_type == "float":
        return float(text)
    if column_type == "bool":
        return _BOOL_VALUES[text.lower()]
    return text


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, cells)`` for every record not on a blank line.

    Empty and whitespace-only lines are blank; a delimiter-only line such as
    ``",,"`` is a record of null cells.
    """
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    records = []
    previous_end = 0
    for row in reader:
        start_line = previous_end + 1
        previous_end = reader.line_num
        if len(row) > 1 or (row and row[0].strip()):
            records.append((start_line, row))
    return records


def _profile_column(
    index: int,
    name: str,
    cells: list[tuple[int, str | None]],
    high_null_threshold: float,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any] | None]:
    """Profile one column given ``(line, value)`` cells (``None`` = missing)."""
    present = [
        (line, value)
        for line, value in cells
        if value is not None and not is_null(value)
    ]
    typed = [(line, value, infer_value_type(value)) for line, value in present]
    type_counts = Counter(value_type for _, _, value_type in typed)
    column_type = _dominant_type(type_counts)

    fitting = [
        _convert(value, column_type)
        for _, value, value_type in typed
        if _fits(value_type, column_type)
    ]
    drift = [
        {
            "line": line,
            "column": name,
            "index": index,
            "value": value,
            "expected_type": column_type,
            "actual_type": value_type,
        }
        for line, value, value_type in typed
        if not _fits(value_type, column_type)
    ]

    row_count = len(cells)
    null_count = row_count - len(present)
    null_rate = round(null_count / row_count, 6) if row_count else 0.0
    profile = {
        "index": index,
        "name": name,
        "type": column_type,
        "type_counts": {t: type_counts[t] for t in TYPE_ORDER if type_counts[t]},
        "null_count": null_count,
        "null_rate": null_rate,
        "distinct_count": len({value.strip() for _, value in present}),
        "min": min(fitting) if fitting else None,
        "max": max(fitting) if fitting else None,
    }
    high_null = None
    if row_count and null_rate > high_null_threshold:
        high_null = {"column": name, "index": index, "null_rate": null_rate}
    return profile, drift, high_null


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` whose first non-blank record is the header.

    ``delimiter`` defaults to :func:`detect_delimiter`.  A column counts as
    high-null when its null rate is strictly greater than
    ``high_null_threshold``.  Cells missing from short rows count as nulls;
    extra cells in long rows are ignored for column statistics.
    """
    delimiter = delimiter or detect_delimiter(text)
    records = _read_records(text, delimiter)
    report: dict[str, Any] = {
        "dialect": {"delimiter": delimiter, "has_header": bool(records)},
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

    (header_line, header), rows = records[0], records[1:]
    width = len(header)
    anomalies = report["anomalies"]
    report["row_count"] = len(rows)
    report["column_count"] = width

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header):
        positions.setdefault(name, []).append(index)
    anomalies["duplicate_headers"] = [
        {"line": header_line, "name": name, "indexes": indexes}
        for name, indexes in positions.items()
        if len(indexes) > 1
    ]
    anomalies["ragged_rows"] = [
        {"line": line, "expected": width, "actual": len(row)}
        for line, row in rows
        if len(row) != width
    ]

    drift: list[dict[str, Any]] = []
    for index, name in enumerate(header):
        cells = [(line, row[index] if index < len(row) else None) for line, row in rows]
        profile, column_drift, high_null = _profile_column(
            index, name, cells, high_null_threshold
        )
        report["columns"].append(profile)
        drift.extend(column_drift)
        if high_null is not None:
            anomalies["high_null_columns"].append(high_null)
    anomalies["type_drift"] = sorted(drift, key=lambda item: (item["line"], item["index"]))
    return report
