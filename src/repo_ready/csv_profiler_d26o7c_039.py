"""Profile CSV text: dialect, per-column statistics and data-quality issues.

The profiler parses CSV text with the standard :mod:`csv` module only.  The
first non-blank record is the header; blank lines are ignored.

Per column the report contains:

* ``type``: ``int``, ``float``, ``bool``, ``iso_date`` or ``string``.  A column
  has a specific type when every non-null value matches it (``int`` values are
  accepted in ``float`` columns).  Otherwise, and for all-null columns, the type
  is ``string``.
* ``null_count`` / ``null_rate``: blank cells over data rows.
* ``distinct_count``: number of distinct non-null values.
* ``min`` / ``max``: bounds of the non-null values, typed by the column type
  (``None`` when the column has no non-null values).

Issues report exact 1-based physical line numbers of the record start:

* ``ragged_rows``: data rows whose cell count differs from the header.
* ``duplicate_headers``: header names that occur more than once.
* ``high_null_columns``: columns whose null rate reaches the threshold.
* ``type_drift_rows``: cells whose type differs from the dominant type of their
  column (only for columns whose dominant type is not ``string``).

Reports are plain ``dict``/``list``/scalar structures that ``json.dumps``
accepts, with columns in header order.  Results are deterministic.
"""

from __future__ import annotations

import csv
import io
import math
import re
from collections import Counter
from datetime import date

__all__ = ["profile_csv"]

_INT_RE = re.compile(r"[+-]?[0-9]+")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_DELIMITER_CANDIDATES = ",;\t|"
_TYPE_PRIORITY = ("int", "float", "bool", "iso_date", "string")


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = 0.5,
) -> dict:
    """Profile CSV ``text`` and return a JSON-serializable report.

    ``delimiter`` is sniffed from the text when ``None``.  ``high_null_threshold``
    is the null rate (0 to 1 inclusive) at or above which a column with at
    least one null is reported in ``high_null_columns``.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if isinstance(high_null_threshold, bool) or not isinstance(
        high_null_threshold, (int, float)
    ):
        raise TypeError("high_null_threshold must be a number")
    if not 0 <= high_null_threshold <= 1:
        raise ValueError("high_null_threshold must be between 0 and 1")
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    elif not isinstance(delimiter, str) or len(delimiter) != 1:
        raise ValueError("delimiter must be a single character")

    dialect = {"delimiter": delimiter, "quotechar": '"'}
    issues: dict[str, list] = {
        "ragged_rows": [],
        "duplicate_headers": [],
        "high_null_columns": [],
        "type_drift_rows": [],
    }
    records = _read_records(text, delimiter)
    if not records:
        return {"dialect": dialect, "row_count": 0, "columns": [], "issues": issues}

    header = [name.strip() for name in records[0][1]]
    data = records[1:]
    row_count = len(data)

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header, start=1):
        positions.setdefault(name, []).append(index)
    for name, indexes in positions.items():
        if len(indexes) > 1:
            issues["duplicate_headers"].append({"name": name, "columns": indexes})

    for line, row in data:
        if len(row) != len(header):
            issues["ragged_rows"].append(
                {"line": line, "expected": len(header), "actual": len(row)}
            )

    columns = []
    for index, name in enumerate(header):
        cells = []
        null_count = 0
        for line, row in data:
            cell = row[index].strip() if index < len(row) else ""
            if cell:
                cells.append((line, cell, _classify(cell)))
            else:
                null_count += 1
        null_rate = null_count / row_count if row_count else 0.0
        column_type = _column_type({kind for _, _, kind in cells})
        minimum, maximum = _bounds(column_type, cells)
        columns.append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({value for _, value, _ in cells}),
                "min": minimum,
                "max": maximum,
            }
        )
        if null_count and null_rate >= high_null_threshold:
            issues["high_null_columns"].append({"column": name, "null_rate": null_rate})
        issues["type_drift_rows"].extend(_drift_rows(name, cells))

    return {
        "dialect": dialect,
        "row_count": row_count,
        "columns": columns,
        "issues": issues,
    }


def _sniff_delimiter(text: str) -> str:
    try:
        return csv.Sniffer().sniff(text[:4096], delimiters=_DELIMITER_CANDIDATES).delimiter
    except csv.Error:
        return ","


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, row)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records: list[tuple[int, list[str]]] = []
    last_line = 0
    try:
        for row in reader:
            if row:
                records.append((last_line + 1, row))
            last_line = reader.line_num
    except csv.Error as exc:
        raise ValueError(f"malformed CSV near line {last_line + 1}: {exc}") from exc
    return records


def _classify(value: str) -> str:
    """Return the cell type of a stripped, non-empty value."""
    if value.lower() in ("true", "false"):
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


def _column_type(kinds: set[str]) -> str:
    if not kinds:
        return "string"
    if kinds == {"int"}:
        return "int"
    if kinds <= {"int", "float"}:
        return "float"
    if len(kinds) == 1:
        return next(iter(kinds))
    return "string"


def _bounds(column_type: str, cells: list[tuple[int, str, str]]):
    if not cells:
        return None, None
    if column_type == "int":
        values = [int(value) for _, value, _ in cells]
    elif column_type == "float":
        values = [float(value) for _, value, _ in cells]
    elif column_type == "bool":
        values = [value.lower() == "true" for _, value, _ in cells]
    else:
        values = [value for _, value, _ in cells]
    return min(values), max(values)


def _drift_rows(name: str, cells: list[tuple[int, str, str]]) -> list[dict]:
    """Return rows whose type disagrees with the column's dominant type."""
    kinds = {kind for _, _, kind in cells}
    # Integers in a column that also holds floats are treated as floats.
    labels = [
        "float" if kind == "int" and "float" in kinds else kind
        for _, _, kind in cells
    ]
    if not labels:
        return []
    counts = Counter(labels)
    dominant = max(
        counts, key=lambda kind: (counts[kind], -_TYPE_PRIORITY.index(kind))
    )
    if dominant == "string":
        return []
    return [
        {"line": line, "column": name, "value": value, "expected_type": dominant}
        for (line, value, _), label in zip(cells, labels)
        if label != dominant
    ]
