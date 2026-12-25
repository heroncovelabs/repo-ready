"""Profile CSV text: infer column types and flag data-quality anomalies.

The profiler uses only the standard library (:mod:`csv`, :mod:`re`,
:mod:`datetime`).  :func:`profile_csv` returns a JSON-serializable dict:

* ``dialect``: the delimiter used (sniffed unless given) and the quote char.
* ``row_count`` / ``column_count``: data rows (blank lines skipped) and header width.
* ``columns``: one entry per header position, in column order, with
  ``type`` (``bool``, ``int``, ``float``, ``iso_date`` or ``string``),
  ``null_count``, ``null_rate``, ``distinct_count`` and ``min``/``max``
  bounds (``None`` for bool columns and for columns with no values).
* ``issues``: sorted by line, type and column.  Issue types are
  ``duplicate_header``, ``ragged_row``, ``type_drift`` (cell whose type group
  differs from the dominant non-string group of its column) and ``high_null``.

Line numbers are 1-based physical lines of the source text; a quoted field
spanning several lines reports the line where its record starts.  A cell is
null when it is empty or whitespace only; cells missing from short rows are
null too.
"""

from __future__ import annotations

import csv
import datetime
import io
import math
import re
from collections import Counter
from typing import Any

__all__ = ["DEFAULT_HIGH_NULL_THRESHOLD", "profile_csv"]

DEFAULT_HIGH_NULL_THRESHOLD = 0.5

_INT_RE = re.compile(r"[+-]?[0-9]+")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+\.[0-9]*|\.[0-9]+|[0-9]+)(?:[eE][+-]?[0-9]+)?")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_GROUP_OF = {"int": "numeric", "float": "numeric", "bool": "bool", "iso_date": "iso_date", "string": "string"}


def _cell_type(value: str) -> str:
    """Return the inferred type of one stripped, non-empty cell."""
    if value.lower() in ("true", "false"):
        return "bool"
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value) and math.isfinite(float(value)):
        return "float"
    if _DATE_RE.fullmatch(value):
        try:
            datetime.date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _column_type(types: set[str]) -> str:
    """Combine the cell types of a column into one column type."""
    if not types:
        return "string"
    if len(types) == 1:
        return next(iter(types))
    if types == {"int", "float"}:
        return "float"
    return "string"


def _dominant_group(groups: Counter) -> str | None:
    """Return the unique most common group, or ``None`` when there is a tie."""
    ranked = groups.most_common()
    if not ranked:
        return None
    if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
        return None
    return ranked[0][0]


def _sniff_delimiter(text: str) -> str:
    try:
        return csv.Sniffer().sniff(text[:4096], delimiters=",;\t|").delimiter
    except csv.Error:
        return ","


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report.

    ``delimiter`` is sniffed from the text when ``None``.  ``high_null_threshold``
    (0 to 1 inclusive) is the null rate at or above which a column is reported
    as ``high_null``.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if (
        isinstance(high_null_threshold, bool)
        or not isinstance(high_null_threshold, (int, float))
        or not 0 <= high_null_threshold <= 1
    ):
        raise ValueError("high_null_threshold must be a number between 0 and 1")
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    elif not isinstance(delimiter, str) or len(delimiter) != 1:
        raise ValueError("delimiter must be a single character")

    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, quotechar='"')
    records: list[tuple[int, list[str]]] = []
    while True:
        start = reader.line_num + 1
        try:
            row = next(reader)
        except StopIteration:
            break
        if row and not (len(row) == 1 and not row[0].strip()):
            records.append((start, row))

    if records:
        header_line, header = records[0]
        data = records[1:]
    else:
        header_line, header, data = 0, [], []

    names = [cell.strip() for cell in header]
    width = len(names)
    row_count = len(data)
    issues: list[dict[str, Any]] = []

    name_counts = Counter(names)
    for name in sorted(n for n, count in name_counts.items() if count > 1):
        indices = [i for i, n in enumerate(names) if n == name]
        issues.append(
            {"type": "duplicate_header", "line": header_line, "column": name, "indices": indices}
        )

    for line, row in data:
        if len(row) != width:
            issues.append(
                {"type": "ragged_row", "line": line, "expected": width, "actual": len(row)}
            )

    columns: list[dict[str, Any]] = []
    for index, name in enumerate(names):
        cells = [
            (line, row[index].strip() if index < len(row) else "") for line, row in data
        ]
        present = [(line, value) for line, value in cells if value]
        typed = [(line, value, _cell_type(value)) for line, value in present]
        null_count = row_count - len(present)
        col_type = _column_type({t for _, _, t in typed})

        dominant = _dominant_group(Counter(_GROUP_OF[t] for _, _, t in typed))
        if dominant not in (None, "string"):
            for line, value, cell_type in typed:
                if _GROUP_OF[cell_type] != dominant:
                    issues.append(
                        {
                            "type": "type_drift",
                            "line": line,
                            "column": name,
                            "expected": dominant,
                            "actual": cell_type,
                            "value": value,
                        }
                    )

        min_value: Any = None
        max_value: Any = None
        if typed and col_type in ("int", "float", "iso_date", "string"):
            convert = int if col_type == "int" else float if col_type == "float" else str
            values = [convert(value) for _, value, _ in typed]
            min_value, max_value = min(values), max(values)

        ratio = null_count / row_count if row_count else 0.0
        columns.append(
            {
                "index": index,
                "name": name,
                "type": col_type,
                "null_count": null_count,
                "null_rate": round(ratio, 4),
                "distinct_count": len({value for _, value, _ in typed}),
                "min": min_value,
                "max": max_value,
            }
        )
        if row_count and ratio >= high_null_threshold:
            issues.append({"type": "high_null", "column": name, "null_rate": round(ratio, 4)})

    issues.sort(key=lambda issue: (issue.get("line", 0), issue["type"], issue.get("column", "")))
    return {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "row_count": row_count,
        "column_count": width,
        "columns": columns,
        "issues": issues,
    }
