"""Profile CSV text: column types, null statistics and data-quality issues.

Only :mod:`csv` from the standard library is used for parsing.  The first
non-blank record is the header; blank lines are skipped everywhere.

Column types
------------
Every non-null cell is classified as ``bool`` (``true``/``false``, any case),
``int``, ``float`` (finite values only), ``iso_date`` (a valid ``YYYY-MM-DD``
date) or ``string``.  A column takes the type of its majority family when that
family holds strictly more than half of the non-null cells: ``int`` and
``float`` count as one numeric family and the column is ``float`` when any
cell is a float.  Otherwise, and for string majorities, the column is
``string``.

``min``/``max`` are taken over the cells that fit the column type: numbers
numerically, booleans as ``False``/``True``, ISO dates and strings
lexicographically (which orders ISO dates chronologically).  They are ``None``
when a column has no non-null cells.

Issues
------
Every issue is a dict with ``kind`` and a 1-based physical ``line`` (the line
where the record starts; a quoted field may span several lines).

``duplicate_header``
    A header name repeats an earlier one.  ``line`` is the header line.
``ragged_row``
    A data row has a different number of fields than the header.  Missing
    fields count as nulls and extra fields are ignored for profiling.
``type_drift``
    A non-null cell does not fit the column type.  ``expected`` is the column
    type.
``high_null_column``
    The null rate is strictly greater than ``high_null_threshold``.  Column
    level, so ``line`` is ``None``.

Row issues are ordered by line, then kind and column index.
"""

from __future__ import annotations

import csv
import io
import math
import re
from collections import Counter
from datetime import date

__all__ = ["profile_csv", "HIGH_NULL_THRESHOLD"]

HIGH_NULL_THRESHOLD = 0.5

_INT_RE = re.compile(r"[+-]?[0-9]+")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+\.[0-9]*|\.[0-9]+|[0-9]+)(?:[eE][+-]?[0-9]+)?")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_BOOLS = {"true": True, "false": False}
_NUMERIC = ("int", "float")


def _cell_kind(value: str) -> str:
    """Classify one stripped, non-empty cell."""
    if value.lower() in _BOOLS:
        return "bool"
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value) and math.isfinite(float(value)):
        return "float"
    if _DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _column_type(kinds: list[str]) -> str:
    """Return the column type for the kinds of its non-null cells."""
    if not kinds:
        return "string"
    families = Counter("numeric" if k in _NUMERIC else k for k in kinds)
    family, count = families.most_common(1)[0]
    if family == "string" or count * 2 <= len(kinds):
        return "string"
    if family == "numeric":
        return "float" if "float" in kinds else "int"
    return family


def _fits(column_type: str, kind: str) -> bool:
    """Return True when a cell of ``kind`` belongs to a ``column_type`` column."""
    if column_type == "string":
        return True
    if column_type in _NUMERIC:
        return kind in _NUMERIC
    return kind == column_type


def _typed(column_type: str, value: str):
    """Convert a conforming stripped cell to its comparable Python value."""
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return _BOOLS[value.lower()]
    return value


def profile_csv(
    text: str,
    *,
    delimiter: str = ",",
    high_null_threshold: float = HIGH_NULL_THRESHOLD,
) -> dict:
    """Profile CSV ``text`` and return a JSON-serializable report.

    The report has ``row_count`` (data rows, header and blank lines excluded),
    ``column_count``, ``columns`` (in header order, each with ``name``,
    ``index``, ``type``, ``null_count``, ``null_rate``, ``distinct_count``,
    ``min`` and ``max``) and ``issues``.

    Raises ``TypeError`` for non-string input, ``ValueError`` for a threshold
    outside ``[0, 1]`` or malformed CSV (for example a field over the
    :mod:`csv` field size limit).
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if not 0 <= high_null_threshold <= 1:
        raise ValueError("high_null_threshold must be between 0 and 1")

    records: list[tuple[int, list[str]]] = []
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    start = 1
    try:
        for row in reader:
            line = start
            start = reader.line_num + 1
            if row:
                records.append((line, row))
    except csv.Error as exc:
        raise ValueError(f"malformed CSV near line {start}: {exc}") from exc

    if not records:
        return {"row_count": 0, "column_count": 0, "columns": [], "issues": []}

    header_line, header = records[0]
    data = records[1:]
    width = len(header)
    issues: list[dict] = []

    first_seen: dict[str, int] = {}
    for index, name in enumerate(header):
        if name in first_seen:
            issues.append(
                {
                    "kind": "duplicate_header",
                    "line": header_line,
                    "column": name,
                    "index": index,
                    "first_index": first_seen[name],
                }
            )
        else:
            first_seen[name] = index

    cells: list[list[tuple[int, str]]] = [[] for _ in range(width)]
    row_issues: list[dict] = []
    for line, row in data:
        if len(row) != width:
            row_issues.append(
                {
                    "kind": "ragged_row",
                    "line": line,
                    "column": None,
                    "index": None,
                    "expected": width,
                    "actual": len(row),
                }
            )
        for index in range(width):
            value = row[index].strip() if index < len(row) else ""
            cells[index].append((line, value))

    row_count = len(data)
    columns: list[dict] = []
    high_null: list[dict] = []
    for index, name in enumerate(header):
        values = cells[index]
        present = [(line, value) for line, value in values if value != ""]
        kinds = [_cell_kind(value) for _, value in present]
        column_type = _column_type(kinds)

        if column_type != "string":
            for (line, value), kind in zip(present, kinds):
                if not _fits(column_type, kind):
                    row_issues.append(
                        {
                            "kind": "type_drift",
                            "line": line,
                            "column": name,
                            "index": index,
                            "expected": column_type,
                            "value": value,
                        }
                    )

        typed = [
            _typed(column_type, value)
            for (_, value), kind in zip(present, kinds)
            if _fits(column_type, kind)
        ]
        null_count = len(values) - len(present)
        null_rate = null_count / row_count if row_count else 0.0
        columns.append(
            {
                "name": name,
                "index": index,
                "type": column_type,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({value for _, value in present}),
                "min": min(typed) if typed else None,
                "max": max(typed) if typed else None,
            }
        )
        if row_count and null_rate > high_null_threshold:
            high_null.append(
                {
                    "kind": "high_null_column",
                    "line": None,
                    "column": name,
                    "index": index,
                    "null_rate": null_rate,
                }
            )

    row_issues.sort(
        key=lambda issue: (
            issue["line"],
            issue["kind"],
            issue["index"] if issue["index"] is not None else -1,
        )
    )
    issues.extend(row_issues)
    issues.extend(high_null)
    return {
        "row_count": row_count,
        "column_count": width,
        "columns": columns,
        "issues": issues,
    }
