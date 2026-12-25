"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

Pure standard library (``csv`` for parsing).  :func:`profile_csv` takes CSV
text whose first non-blank record is the header and returns a JSON-serializable
report::

    {
        "dialect": {"delimiter": ",", "quotechar": "\\""},
        "header_line": 1,
        "row_count": 3,
        "columns": [  # in header order
            {"index": 1, "name": "id", "type": "int", "null_count": 0,
             "null_rate": 0.0, "distinct_count": 3, "min": 1, "max": 3},
            ...
        ],
        "anomalies": {
            "ragged_rows": [{"line": 4, "expected": 2, "found": 3}],
            "duplicate_headers": [{"line": 1, "name": "id", "indexes": [1, 3]}],
            "high_null_columns": [{"index": 2, "name": "x", "null_rate": 0.75}],
            "type_drift": [{"line": 5, "index": 1, "name": "id",
                            "value": "abc", "expected": "int", "found": "string"}],
        },
    }

Line numbers are 1-based physical lines of the input and point at the line on
which a record starts, so quoted fields spanning several lines are handled.
Blank lines are skipped.

Values that are empty or one of ``null``, ``none``, ``na``, ``n/a`` (any case)
are nulls.  Cells missing from short ragged rows also count as nulls; extra
cells of long rows are ignored.  Every other value is classified as ``bool``
(``true``/``false``/``yes``/``no``), ``int``, ``float``, ``iso_date``
(``YYYY-MM-DD``) or ``string``.  A column's type is its most common value type,
where ints count as floats once a column holds any float; ties go to the
earlier type in that list.  Non-null values that do not fit the column type
are reported as type drift (ordered by column, then line), and ``min``/``max``
are taken over the values that do fit.
"""

from __future__ import annotations

import csv
import io
import re
from collections import Counter
from datetime import date
from typing import Any

__all__ = ["TYPES", "profile_csv"]

TYPES = ("int", "float", "bool", "iso_date", "string")
CANDIDATE_DELIMITERS = (",", ";", "\t", "|")
NULL_TOKENS = frozenset({"", "null", "none", "na", "n/a"})
BOOL_TOKENS = {"true": True, "yes": True, "false": False, "no": False}

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _is_null(value: str) -> bool:
    return value.strip().lower() in NULL_TOKENS


def _classify(value: str) -> tuple[str, Any]:
    """Return ``(type, parsed value)`` for a non-null cell."""
    text = value.strip()
    lowered = text.lower()
    if lowered in BOOL_TOKENS:
        return "bool", BOOL_TOKENS[lowered]
    if _INT_RE.fullmatch(text):
        return "int", int(text)
    if _FLOAT_RE.fullmatch(text):
        return "float", float(text)
    if _DATE_RE.fullmatch(text):
        try:
            return "iso_date", date.fromisoformat(text).isoformat()
        except ValueError:
            pass
    return "string", text


def _detect_delimiter(text: str) -> str:
    """Pick the candidate delimiter that splits the header into most fields."""
    first_line = next((line for line in text.splitlines() if line.strip()), "")
    best, best_count = CANDIDATE_DELIMITERS[0], 0
    for candidate in CANDIDATE_DELIMITERS:
        fields = next(csv.reader([first_line], delimiter=candidate), [])
        if len(fields) > best_count:
            best, best_count = candidate, len(fields)
    return best


def _records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Parse non-blank records paired with the 1-based line they start on."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    next_line = 1
    for row in reader:
        start, next_line = next_line, reader.line_num + 1
        if any(cell.strip() for cell in row):
            records.append((start, row))
    return records


def _column_type(type_counts: Counter[str]) -> str:
    if not type_counts:
        return "string"
    counts = Counter(type_counts)
    if counts["float"]:
        counts["float"] += counts.pop("int", 0)
    return max(TYPES, key=lambda name: (counts[name], -TYPES.index(name)))


def _fits(found: str, expected: str) -> bool:
    return found == expected or (found == "int" and expected == "float")


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    null_threshold: float = 0.5,
) -> dict[str, Any]:
    """Profile CSV ``text`` and report data-quality anomalies.

    ``delimiter`` defaults to auto-detection among ``,``, ``;``, tab and
    ``|``.  Columns whose null rate is at least ``null_threshold`` are
    reported as high-null.
    """
    if delimiter is None:
        delimiter = _detect_delimiter(text)
    records = _records(text, delimiter)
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
    names = [name.strip() for name in header]
    rows = records[1:]
    width = len(names)
    anomalies = report["anomalies"]
    report["header_line"] = header_line
    report["row_count"] = len(rows)

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(names, start=1):
        positions.setdefault(name, []).append(index)
    anomalies["duplicate_headers"] = [
        {"line": header_line, "name": name, "indexes": indexes}
        for name, indexes in positions.items()
        if len(indexes) > 1
    ]

    cells: list[list[tuple[int, str, str, Any]]] = [[] for _ in names]
    null_counts = [0] * width
    for line, row in rows:
        if len(row) != width:
            anomalies["ragged_rows"].append(
                {"line": line, "expected": width, "found": len(row)}
            )
        for position in range(width):
            value = row[position] if position < len(row) else ""
            if _is_null(value):
                null_counts[position] += 1
            else:
                found, parsed = _classify(value)
                cells[position].append((line, value, found, parsed))

    for position, name in enumerate(names):
        column_cells = cells[position]
        column_type = _column_type(Counter(found for _, _, found, _ in column_cells))
        fitting = []
        for line, value, found, parsed in column_cells:
            if _fits(found, column_type):
                fitting.append(parsed)
            else:
                anomalies["type_drift"].append(
                    {
                        "line": line,
                        "index": position + 1,
                        "name": name,
                        "value": value,
                        "expected": column_type,
                        "found": found,
                    }
                )
        null_rate = round(null_counts[position] / len(rows), 4) if rows else 0.0
        report["columns"].append(
            {
                "index": position + 1,
                "name": name,
                "type": column_type,
                "null_count": null_counts[position],
                "null_rate": null_rate,
                "distinct_count": len({value.strip() for _, value, _, _ in column_cells}),
                "min": min(fitting) if fitting else None,
                "max": max(fitting) if fitting else None,
            }
        )
        if rows and null_rate >= null_threshold:
            anomalies["high_null_columns"].append(
                {"index": position + 1, "name": name, "null_rate": null_rate}
            )
    return report
