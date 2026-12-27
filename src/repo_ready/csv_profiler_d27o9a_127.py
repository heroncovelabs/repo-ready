"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

The profiler works on CSV *text* using only the standard library (:mod:`csv`).

Dialect detection (when no delimiter is given) tries ``, ; <tab> |`` and keeps
the candidate under which the most records have the same width as the header.

Per-column profile (columns are reported in header order):

* ``type``: one of ``int``, ``float``, ``bool``, ``iso_date``, ``string``.  A
  column is typed by its non-null cells; ``int`` and ``float`` cells combine to
  ``float``; any other mixture is ``string``.  An all-null column is ``string``.
* ``null_count`` / ``null_rate``: empty (or whitespace-only) cells.  Cells that
  are missing from a ragged row count as nulls.
* ``distinct_count``: distinct non-null stripped values.
* ``min`` / ``max``: numeric bounds for numeric columns, lexicographic bounds
  for ``iso_date`` and ``string`` columns (ISO dates sort chronologically), and
  ``None`` for ``bool`` columns or when there are no values.

Anomalies (``issues``), each with a 1-based physical ``line`` where applicable:

* ``ragged_row``: a data record whose width differs from the header.
* ``duplicate_header``: a header name that already appeared earlier.
* ``type_drift``: a non-null cell whose type family differs from the column's
  majority family (``numeric`` for int/float, otherwise the type name).  Columns
  whose majority is ``string`` are not checked for drift.
* ``high_null``: a column whose null rate is at least ``null_threshold``
  (``line`` is ``None``).

Blank physical lines are not records and are ignored.  Line numbers count
physical lines, so a quoted field spanning several lines reports its first line.
"""

from __future__ import annotations

import csv
import datetime
import io
import json
import math
import re
from collections import Counter
from typing import Any

__all__ = ["profile_csv", "dumps_report"]

_CANDIDATE_DELIMITERS = (",", ";", "\t", "|")
_INT_RE = re.compile(r"[+-]?[0-9]+")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+\.[0-9]*|\.[0-9]+|[0-9]+)(?:[eE][+-]?[0-9]+)?")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_TYPE_ORDER = ("int", "float", "bool", "iso_date", "string")
_FAMILY_ORDER = ("numeric", "bool", "iso_date", "string")


def _records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank CSV record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records: list[tuple[int, list[str]]] = []
    start = 1
    for fields in reader:
        if fields:
            records.append((start, fields))
        start = reader.line_num + 1
    return records


def _detect_delimiter(text: str) -> str:
    """Pick the candidate delimiter that gives the most width-consistent rows."""
    best: str | None = None
    best_key: tuple[int, int, int] | None = None
    for index, candidate in enumerate(_CANDIDATE_DELIMITERS):
        try:
            records = _records(text, candidate)
        except csv.Error:
            continue
        if not records:
            break
        width = len(records[0][1])
        if width < 2:
            continue
        consistent = sum(1 for _, fields in records if len(fields) == width)
        key = (consistent, width, -index)
        if best_key is None or key > best_key:
            best_key = key
            best = candidate
    return best or ","


def _cell_type(value: str) -> str:
    """Infer the type of one stripped, non-empty cell."""
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value) and math.isfinite(float(value)):
        return "float"
    if value.lower() in ("true", "false"):
        return "bool"
    if _DATE_RE.fullmatch(value):
        try:
            datetime.date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _column_type(types: set[str]) -> str:
    if not types:
        return "string"
    if types <= {"int", "float"}:
        return "float" if "float" in types else "int"
    if len(types) == 1:
        return next(iter(types))
    return "string"


def _family(cell_type: str) -> str:
    return "numeric" if cell_type in ("int", "float") else cell_type


def _bounds(column_type: str, typed: list[tuple[int, str, str]]) -> tuple[Any, Any]:
    if not typed:
        return None, None
    if column_type in ("int", "float"):
        if column_type == "float":
            numbers: list[int | float] = [float(v) for _, v, _ in typed]
        else:
            numbers = [int(v) for _, v, _ in typed]
        return min(numbers), max(numbers)
    if column_type in ("iso_date", "string"):
        strings = [v for _, v, _ in typed]
        return min(strings), max(strings)
    return None, None


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    null_threshold: float = 0.5,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report.

    ``delimiter`` overrides dialect detection.  ``null_threshold`` is the null
    rate (0..1 inclusive) at or above which a column is reported as ``high_null``.
    Raises ``ValueError`` for malformed CSV or invalid arguments.
    """
    if not isinstance(text, str):
        raise TypeError("text must be str")
    if not 0.0 <= null_threshold <= 1.0:
        raise ValueError("null_threshold must be between 0 and 1")
    if delimiter is None:
        delimiter = _detect_delimiter(text)
    elif len(delimiter) != 1:
        raise ValueError("delimiter must be a single character")

    dialect = {"delimiter": delimiter, "quotechar": '"'}
    try:
        records = _records(text, delimiter)
    except csv.Error as exc:
        raise ValueError(f"invalid CSV: {exc}") from exc
    if not records:
        return {"dialect": dialect, "row_count": 0, "column_count": 0, "columns": [], "issues": []}

    header_line, header = records[0]
    width = len(header)
    data = records[1:]
    row_count = len(data)
    lines = [line for line, _ in data]
    issues: list[dict[str, Any]] = []

    seen: dict[str, int] = {}
    for index, name in enumerate(header):
        if name in seen:
            issues.append(
                {
                    "kind": "duplicate_header",
                    "line": header_line,
                    "column": name,
                    "column_index": index,
                    "first_index": seen[name],
                }
            )
        else:
            seen[name] = index

    cells: list[list[str]] = [[] for _ in range(width)]
    for line, fields in data:
        if len(fields) != width:
            issues.append(
                {"kind": "ragged_row", "line": line, "expected": width, "actual": len(fields)}
            )
        for index in range(width):
            cells[index].append(fields[index].strip() if index < len(fields) else "")

    columns: list[dict[str, Any]] = []
    for index, name in enumerate(header):
        typed = [
            (lines[row], value, _cell_type(value))
            for row, value in enumerate(cells[index])
            if value != ""
        ]
        null_count = row_count - len(typed)
        null_rate = round(null_count / row_count, 6) if row_count else 0.0
        column_type = _column_type({cell_type for _, _, cell_type in typed})
        minimum, maximum = _bounds(column_type, typed)
        columns.append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "non_null_count": len(typed),
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({value for _, value, _ in typed}),
                "min": minimum,
                "max": maximum,
            }
        )

        if typed:
            families = Counter(_family(cell_type) for _, _, cell_type in typed)
            baseline = max(
                families,
                key=lambda fam: (families[fam], -_FAMILY_ORDER.index(fam)),
            )
            if baseline != "string":
                for line, value, cell_type in typed:
                    if _family(cell_type) != baseline:
                        issues.append(
                            {
                                "kind": "type_drift",
                                "line": line,
                                "column": name,
                                "column_index": index,
                                "expected": baseline,
                                "actual": cell_type,
                            }
                        )

        if row_count and null_rate >= null_threshold:
            issues.append(
                {
                    "kind": "high_null",
                    "line": None,
                    "column": name,
                    "column_index": index,
                    "null_rate": null_rate,
                    "threshold": null_threshold,
                }
            )

    issues.sort(
        key=lambda issue: (
            issue.get("line") or 0,
            issue["kind"],
            issue.get("column_index", -1),
        )
    )
    return {
        "dialect": dialect,
        "row_count": row_count,
        "column_count": width,
        "columns": columns,
        "issues": issues,
    }


def dumps_report(report: dict[str, Any]) -> str:
    """Serialize a report to a stable JSON string."""
    return json.dumps(report, sort_keys=True, indent=2)
