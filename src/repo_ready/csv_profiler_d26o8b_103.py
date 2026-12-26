"""Profile CSV text: infer column types and detect data-quality anomalies.

Only the Python standard library is used.  The input is CSV *text*; the first
non-blank record is the header and every later non-blank record is a data row.

Per column the profile reports the inferred ``type`` (one of ``int``,
``float``, ``bool``, ``iso_date`` or ``string``), ``null_count``,
``null_rate``, ``distinct_count`` and ``min``/``max`` bounds.  A cell is
null when it is empty or whitespace-only.  Missing trailing cells in a ragged
row count as nulls.

Type inference: the column type is the single cell type when all non-null
cells agree; ``int`` and ``float`` together give ``float``.  Otherwise the most
frequent cell type wins (ties prefer the more general type).  ``string`` is
the fallback and accepts every value, so it never yields drift rows.

Anomalies reported (line numbers are 1-based physical lines in the text):

* ``ragged_rows``: rows whose field count differs from the header.
* ``duplicate_headers``: header names that occur more than once.
* ``high_null_columns``: columns whose null rate exceeds the threshold.
* ``type_drift_rows``: cells whose type does not fit the column type.

Results are deterministic and JSON-serializable; columns keep header order.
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

# Tie-break order when several cell types are equally frequent: more general wins.
_TIE_RANK = {"string": 4, "iso_date": 3, "bool": 2, "float": 1, "int": 0}


def _classify(value: str) -> str:
    """Return the type of a non-null, stripped cell value."""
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


def _fits(cell_type: str, column_type: str) -> bool:
    """Return True when a cell of ``cell_type`` is valid in ``column_type``."""
    return cell_type == column_type or (column_type == "float" and cell_type == "int")


def _column_type(counts: Counter) -> str:
    """Pick the column type from the counts of non-null cell types."""
    if not counts:
        return "string"
    if set(counts) <= {"int", "float"}:
        return "float" if "float" in counts else "int"
    if len(counts) == 1:
        return next(iter(counts))
    return max(counts, key=lambda t: (counts[t], _TIE_RANK[t]))


def _bounds(column_type: str, values: list[str]) -> tuple[object, object]:
    """Return (min, max) of values that fit the column type."""
    if not values or column_type == "bool":
        return None, None
    if column_type in ("int", "float"):
        nums = [int(v) if column_type == "int" else float(v) for v in values]
        return min(nums), max(nums)
    return min(values), max(values)


def profile_csv(
    text: str,
    *,
    delimiter: str = ",",
    high_null_threshold: float = 0.5,
) -> dict:
    """Profile CSV ``text`` and return a JSON-serializable report.

    Raises ``TypeError`` for non-string ``text``, ``ValueError`` for a
    delimiter that is not one character, a threshold outside ``[0, 1]``, or
    malformed CSV.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if not isinstance(delimiter, str) or len(delimiter) != 1:
        raise ValueError("delimiter must be a single character")
    if isinstance(high_null_threshold, bool) or not isinstance(
        high_null_threshold, (int, float)
    ):
        raise TypeError("high_null_threshold must be a number")
    if not 0.0 <= high_null_threshold <= 1.0:
        raise ValueError("high_null_threshold must be between 0 and 1")

    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    header: list[str] | None = None
    rows: list[tuple[int, list[str]]] = []
    prev_line = 0
    try:
        for record in reader:
            start = prev_line + 1
            prev_line = reader.line_num
            if not record:
                continue
            if header is None:
                header = record
            else:
                rows.append((start, record))
    except csv.Error as exc:
        raise ValueError(f"malformed CSV: {exc}") from exc

    if header is None:
        return {
            "row_count": 0,
            "columns": [],
            "duplicate_headers": [],
            "ragged_rows": [],
            "high_null_columns": [],
            "type_drift_rows": [],
        }

    width = len(header)
    row_count = len(rows)

    counts = Counter(header)
    duplicate_headers = [name for name in dict.fromkeys(header) if counts[name] > 1]

    ragged_rows = [
        {"line": line, "expected": width, "actual": len(row)}
        for line, row in rows
        if len(row) != width
    ]

    columns: list[dict] = []
    column_types: list[str] = []
    for index, name in enumerate(header):
        null_count = 0
        cells: list[tuple[str, str]] = []  # (stripped value, cell type)
        for _, row in rows:
            raw = row[index] if index < len(row) else ""
            value = raw.strip()
            if not value:
                null_count += 1
            else:
                cells.append((value, _classify(value)))
        column_type = _column_type(Counter(ctype for _, ctype in cells))
        column_types.append(column_type)
        fitting = [value for value, ctype in cells if _fits(ctype, column_type)]
        low, high = _bounds(column_type, fitting)
        columns.append(
            {
                "name": name,
                "index": index,
                "type": column_type,
                "null_count": null_count,
                "null_rate": round(null_count / row_count, 6) if row_count else 0.0,
                "distinct_count": len({value for value, _ in cells}),
                "min": low,
                "max": high,
            }
        )

    high_null_columns = [
        column["name"]
        for column in columns
        if column["null_rate"] > high_null_threshold
    ]

    type_drift_rows: list[dict] = []
    for line, row in rows:
        for index in range(min(len(row), width)):
            value = row[index].strip()
            column_type = column_types[index]
            if not value or column_type == "string":
                continue
            cell_type = _classify(value)
            if not _fits(cell_type, column_type):
                type_drift_rows.append(
                    {
                        "line": line,
                        "column": header[index],
                        "value": value,
                        "type": cell_type,
                        "expected_type": column_type,
                    }
                )

    return {
        "row_count": row_count,
        "columns": columns,
        "duplicate_headers": duplicate_headers,
        "ragged_rows": ragged_rows,
        "high_null_columns": high_null_columns,
        "type_drift_rows": type_drift_rows,
    }
