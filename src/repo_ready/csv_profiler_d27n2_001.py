"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

Pure standard library (:mod:`csv`).  :func:`profile_csv` takes CSV text and
returns a JSON-serializable report::

    report = profile_csv("id,amount\\n1,2.5\\n2,x\\n")

Column types are one of ``int``, ``float``, ``bool``, ``iso_date`` or
``string``.  Empty cells (blank after stripping whitespace) and cells missing
from short rows are nulls.  Every reported line number is the 1-based
physical line on which the record starts.

Column type
-----------
The type of a column is the most common type among its non-null cells.  An
``int`` cell counts as ``float`` once the column holds at least one ``float``
cell.  Ties go to the type that appears first in the column.  Every other
non-null cell is type drift and is reported with its line, even in a short
column.  A column with no non-null cells is typed ``string``.

Findings
--------
``ragged_rows``
    Data rows whose width differs from the header.  Missing cells of a short
    row count as empty cells.
``duplicate_headers``
    Header names used by more than one column, with the header line.
``high_null_columns``
    Columns whose null rate reaches the threshold, with the header line and
    the lines of all their empty cells.
``type_drift``
    Non-null cells whose type differs from their column type.

Blank lines are not records and are skipped.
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
    "DEFAULT_HIGH_NULL_THRESHOLD",
    "DELIMITER_CANDIDATES",
    "TYPE_NAMES",
    "classify_value",
    "detect_delimiter",
    "profile_csv",
    "profile_to_json",
]

DELIMITER_CANDIDATES: tuple[str, ...] = (",", ";", "\t", "|")
TYPE_NAMES: tuple[str, ...] = ("int", "float", "bool", "iso_date", "string")
DEFAULT_HIGH_NULL_THRESHOLD = 0.5

_INT_RE = re.compile(r"[+-]?[0-9]+", re.ASCII)
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+\.[0-9]*|\.[0-9]+|[0-9]+)(?:[eE][+-]?[0-9]+)?", re.ASCII)
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", re.ASCII)


def classify_value(value: str) -> str:
    """Return the type name of one stripped, non-empty cell value."""
    if _INT_RE.fullmatch(value):
        try:
            int(value)
        except ValueError:  # pragma: no cover - defensive, digit limit
            pass
        else:
            return "int"
    if _FLOAT_RE.fullmatch(value):
        try:
            if math.isfinite(float(value)):
                return "float"
        except ValueError:  # pragma: no cover - defensive
            pass
    if value.lower() in ("true", "false"):
        return "bool"
    if _DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _read_records(text: str, delimiter: str):
    """Yield ``(start_line, row)`` for every CSV record, including blank ones."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    while True:
        start = reader.line_num + 1
        try:
            row = next(reader)
        except StopIteration:
            return
        yield start, row


def detect_delimiter(text: str) -> str:
    """Pick the delimiter that gives the most consistent field count.

    Candidates are scored by how many non-blank rows share the modal field
    count, then by that count.  A count of one field never beats a split.
    Ties go to the earlier candidate in :data:`DELIMITER_CANDIDATES`.
    """
    best: tuple[tuple[int, int, int], str] | None = None
    for index, candidate in enumerate(DELIMITER_CANDIDATES):
        try:
            widths = Counter(len(row) for _, row in _read_records(text, candidate) if row)
        except csv.Error:
            continue
        if not widths:
            continue
        modal, freq = max(widths.items(), key=lambda kv: (kv[1], kv[0]))
        score = (freq if modal > 1 else 0, modal, -index)
        if best is None or score > best[0]:
            best = (score, candidate)
    return best[1] if best is not None else ","


def _column_type(values: list[str]) -> tuple[str, list[str]]:
    """Return the dominant type and the effective type of every non-null value."""
    raw = [classify_value(v) for v in values]
    has_float = "float" in raw
    effective = ["float" if t == "int" and has_float else t for t in raw]
    if not effective:
        return "string", effective
    order: list[str] = []
    for t in effective:
        if t not in order:
            order.append(t)
    counts = Counter(effective)
    dominant = max(order, key=lambda t: (counts[t], -order.index(t)))
    return dominant, effective


def _typed(value: str, type_name: str) -> Any:
    if type_name == "int":
        return int(value)
    if type_name == "float":
        return float(value)
    if type_name == "bool":
        return value.lower() == "true"
    return value


def _bounds(values: list[str], effective: list[str], dominant: str) -> tuple[Any, Any]:
    typed = [_typed(v, dominant) for v, t in zip(values, effective) if t == dominant]
    if not typed:
        return None, None
    return min(typed), max(typed)


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report.

    ``delimiter`` defaults to :func:`detect_delimiter`.  Columns are listed in
    header order.  Findings list line numbers, so the report can be checked
    against the source file.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if not 0 <= high_null_threshold <= 1:
        raise ValueError("high_null_threshold must be between 0 and 1")
    if delimiter is None:
        delimiter = detect_delimiter(text)

    records = [(line, row) for line, row in _read_records(text, delimiter) if row]
    dialect = {"delimiter": delimiter, "quotechar": '"'}
    findings: dict[str, list[Any]] = {
        "ragged_rows": [],
        "duplicate_headers": [],
        "high_null_columns": [],
        "type_drift": [],
    }
    if not records:
        return {
            "dialect": dialect,
            "header_line": None,
            "column_count": 0,
            "row_count": 0,
            "columns": [],
            "findings": findings,
        }

    header_line, header = records[0]
    body = records[1:]
    width = len(header)

    for line, row in body:
        if len(row) != width:
            findings["ragged_rows"].append({"line": line, "expected": width, "actual": len(row)})

    name_columns: dict[str, list[int]] = {}
    for index, name in enumerate(header):
        name_columns.setdefault(name, []).append(index)
    for name, indexes in name_columns.items():
        if len(indexes) > 1:
            findings["duplicate_headers"].append(
                {"name": name, "header_line": header_line, "columns": indexes}
            )

    columns: list[dict[str, Any]] = []
    drift: list[dict[str, Any]] = []
    for index, name in enumerate(header):
        cells = [
            (line, row[index].strip() if index < len(row) else "")
            for line, row in body
        ]
        empty_lines = [line for line, value in cells if value == ""]
        present = [(line, value) for line, value in cells if value != ""]
        values = [value for _, value in present]
        dominant, effective = _column_type(values)
        for (line, value), observed in zip(present, effective):
            if observed != dominant:
                drift.append(
                    {
                        "line": line,
                        "column": name,
                        "index": index,
                        "value": value,
                        "expected": dominant,
                        "observed": observed,
                    }
                )
        row_count = len(cells)
        null_rate = len(empty_lines) / row_count if row_count else 0.0
        low, high = _bounds(values, effective, dominant)
        column = {
            "index": index,
            "name": name,
            "type": dominant,
            "row_count": row_count,
            "null_count": len(empty_lines),
            "null_rate": null_rate,
            "distinct_count": len(set(values)),
            "min": low,
            "max": high,
            "empty_lines": empty_lines,
        }
        columns.append(column)
        if row_count and null_rate >= high_null_threshold:
            findings["high_null_columns"].append(
                {
                    "column": name,
                    "index": index,
                    "header_line": header_line,
                    "null_rate": null_rate,
                    "empty_lines": empty_lines,
                }
            )

    findings["type_drift"] = sorted(drift, key=lambda d: (d["line"], d["index"]))
    return {
        "dialect": dialect,
        "header_line": header_line,
        "column_count": width,
        "row_count": len(body),
        "columns": columns,
        "findings": findings,
    }


def profile_to_json(report: dict[str, Any]) -> str:
    """Serialize a report with sorted keys so repeated runs compare equal."""
    return json.dumps(report, sort_keys=True, indent=2, allow_nan=False)
