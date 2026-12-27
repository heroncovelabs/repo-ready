"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

Pure standard library (:mod:`csv`).  :func:`profile_csv` takes CSV text and
returns a JSON-serializable dict with:

- ``dialect``: the delimiter, quote character and line terminator used;
- ``row_count``: number of data rows (excluding the header);
- ``columns``: one entry per header column, in header order, each with
  ``name``, ``index``, ``type`` (``int``, ``float``, ``bool``, ``iso_date``,
  ``string`` or ``empty``), ``null_count``, ``null_rate``, ``distinct_count``,
  ``min`` and ``max`` (``None`` when no non-null values exist);
- ``anomalies``: dicts sorted by line, each with ``kind`` and ``line``
  (1-based physical line in the text).  Kinds are ``ragged_row``,
  ``duplicate_header`` and ``high_null_column`` (reported on the header
  line) and ``type_drift`` (a cell whose type conflicts with its column).

A column's type is the most specific type all non-null cells satisfy:
``int`` widens to ``float``; any other mix is ``string``.  ``type_drift`` is
reported for typed columns (not ``string``) whose cells do not match: a
``float`` column accepts ints, every other typed column requires an exact
match.
"""

from __future__ import annotations

import csv
import io
import re
from datetime import date
from typing import Any

__all__ = ["DEFAULT_HIGH_NULL_THRESHOLD", "profile_csv"]

DEFAULT_HIGH_NULL_THRESHOLD = 0.5

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(\d+\.\d*|\.\d+|\d+)([eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_BOOL_VALUES = {"true", "false", "yes", "no"}


def _cell_type(value: str) -> str:
    """Return the specific type of one non-null cell."""
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value):
        return "float"
    if value.lower() in _BOOL_VALUES:
        return "bool"
    if _DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _column_type(cell_types: set[str]) -> str:
    if not cell_types:
        return "empty"
    if len(cell_types) == 1:
        return next(iter(cell_types))
    if cell_types == {"int", "float"}:
        return "float"
    return "string"


def _dominant_type(cells: list[tuple[int, str, str]]) -> str | None:
    """Return the typical non-string cell type, or ``None`` if there is none.

    A type is dominant when it is not ``string`` and covers at least half of
    the non-null cells; ties are broken by type name for determinism.
    """
    if not cells:
        return None
    tally: dict[str, int] = {}
    for _, _, cell_type in cells:
        if cell_type != "string":
            tally[cell_type] = tally.get(cell_type, 0) + 1
    if not tally:
        return None
    best = min(tally, key=lambda t: (-tally[t], t))
    return best if tally[best] * 2 >= len(cells) else None


def _typed_value(value: str, column_type: str) -> Any:
    """Convert a cell to the Python value used for min/max comparison."""
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return value.lower() == "true"
    return value  # iso_date and string compare lexicographically


def _validate(text: object, high_null_threshold: object) -> None:
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")
    if isinstance(high_null_threshold, bool) or not isinstance(
        high_null_threshold, (int, float)
    ):
        raise TypeError("high_null_threshold must be a number")
    if not 0 <= high_null_threshold <= 1:
        raise ValueError(
            f"high_null_threshold must be within [0, 1], got {high_null_threshold}"
        )


def _sniff_dialect(text: str) -> csv.Dialect:
    """Detect the dialect deterministically, falling back to excel."""
    try:
        return csv.Sniffer().sniff(text[:65536], delimiters=",;\t|")
    except csv.Error:
        return csv.excel


def _dialect_info(dialect: type[csv.Dialect] | csv.Dialect) -> dict[str, str]:
    return {
        "delimiter": dialect.delimiter,
        "quotechar": dialect.quotechar,
        "lineterminator": dialect.lineterminator.replace("\r", "\\r").replace("\n", "\\n"),
    }


def _read_rows(text: str, dialect: csv.Dialect) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, row)`` pairs, with 1-based physical start lines."""
    stream = io.StringIO(text, newline="")
    reader = csv.reader(stream, dialect)
    rows: list[tuple[int, list[str]]] = []
    line = 1
    for row in reader:
        rows.append((line, row))
        line = reader.line_num + 1
    return rows


def _empty_report(dialect: type[csv.Dialect] | csv.Dialect) -> dict[str, Any]:
    return {
        "dialect": _dialect_info(dialect),
        "row_count": 0,
        "columns": [],
        "anomalies": [],
    }


def profile_csv(
    text: str,
    *,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic, JSON-ready report.

    The first row is the header.  Empty ``text`` yields no columns and no
    rows.  Raises :class:`TypeError` for non-string text or a non-numeric
    threshold, and :class:`ValueError` when the threshold is outside [0, 1].
    """
    _validate(text, high_null_threshold)
    if text.strip() == "":
        return _empty_report(csv.excel)

    dialect = _sniff_dialect(text)
    rows = _read_rows(text, dialect)
    if not rows:
        return _empty_report(dialect)

    header_line, raw_header = rows[0]
    header = [name.strip() for name in raw_header]
    data_rows = rows[1:]
    width = len(header)
    total = len(data_rows)
    anomalies: list[dict[str, Any]] = []

    counts: dict[str, int] = {}
    for name in header:
        counts[name] = counts.get(name, 0) + 1
    for name, count in counts.items():
        if count > 1:
            anomalies.append(
                {"kind": "duplicate_header", "line": header_line, "column": name, "count": count}
            )

    for line, row in data_rows:
        if len(row) != width:
            anomalies.append(
                {"kind": "ragged_row", "line": line, "expected": width, "actual": len(row)}
            )

    well_formed = [(line, row) for line, row in data_rows if len(row) == width]

    columns: list[dict[str, Any]] = []
    for index, name in enumerate(header):
        cells: list[tuple[int, str, str]] = []
        null_count = 0
        for line, row in well_formed:
            value = row[index]
            if value == "":
                null_count += 1
                continue
            cells.append((line, value, _cell_type(value)))

        column_type = _column_type({cell_type for _, _, cell_type in cells})
        non_null = [value for _, value, _ in cells]
        if non_null:
            typed = [_typed_value(value, column_type) for value in non_null]
            minimum, maximum = min(typed), max(typed)
            if column_type == "string" or column_type == "iso_date":
                minimum, maximum = min(non_null), max(non_null)
        else:
            minimum = maximum = None
        null_rate = round(null_count / total, 6) if total else 0.0
        columns.append(
            {
                "name": name,
                "index": index,
                "type": column_type,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len(set(non_null)),
                "min": minimum,
                "max": maximum,
            }
        )

        if total and null_rate > high_null_threshold:
            anomalies.append(
                {"kind": "high_null_column", "line": header_line, "column": name, "null_rate": null_rate}
            )

        expected = _dominant_type(cells)
        if expected is None:
            continue
        for line, value, cell_type in cells:
            if expected == "float" and cell_type == "int":
                continue
            if cell_type != expected:
                anomalies.append(
                    {
                        "kind": "type_drift",
                        "line": line,
                        "column": name,
                        "expected": expected,
                        "actual": cell_type,
                        "value": value,
                    }
                )

    anomalies.sort(key=lambda a: (a["line"], a["kind"], str(a.get("column", ""))))
    return {
        "dialect": _dialect_info(dialect),
        "row_count": total,
        "columns": columns,
        "anomalies": anomalies,
    }
