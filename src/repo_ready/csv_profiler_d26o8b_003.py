"""Profile CSV text: infer column types, statistics and data-quality anomalies.

The profiler uses only the standard library (:mod:`csv`, :mod:`re`,
:mod:`datetime`).  :func:`profile_csv` returns a JSON-serialisable dict whose
``columns`` list follows the column order of the header.

Column types are one of ``int``, ``float``, ``bool``, ``iso_date`` or
``string``.  A column is typed from its non-null cells: all-numeric columns
(int and float mixed) are ``float`` when any float is present, otherwise the
most common kind wins, and ties fall back to ``string``.  Cells whose kind does
not fit the column type are *type drift*; ``string`` columns never drift.

Anomalies (all line numbers are 1-based physical line numbers of the record's
first line, counting blank lines and quoted newlines):

* ``ragged_rows``: data rows whose cell count differs from the header.  Short
  rows are padded with empty (null) cells for statistics; extra cells are
  ignored for statistics.
* ``duplicate_headers``: header names that occur more than once (reported with
  the header line and the 0-based column indices).
* ``high_null_columns``: columns whose null rate is at least ``null_threshold``.
* ``type_drift_rows``: cells whose kind does not fit the inferred column type.

Blank lines are ignored.  Empty input yields an empty report.
"""

from __future__ import annotations

import csv
import io
import math
import re
from collections import Counter
from datetime import date
from typing import Any

__all__ = ["profile_csv"]

_INT_RE = re.compile(r"[+-]?[0-9]+")
_FLOAT_RE = re.compile(r"[+-]?([0-9]+\.[0-9]*|\.[0-9]+|[0-9]+)([eE][+-]?[0-9]+)?")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


def _kind(value: str) -> str:
    """Return the narrowest kind of a non-empty, stripped cell."""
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


def _column_type(kinds: list[str]) -> str:
    """Infer the column type from the kinds of its non-null cells."""
    if not kinds:
        return "string"
    present = set(kinds)
    if present <= {"int", "float"}:
        return "float" if "float" in present else "int"
    ranked = Counter(kinds).most_common()
    if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
        return "string"
    return ranked[0][0]


def _compatible(column_type: str, kind: str) -> bool:
    if column_type == "string":
        return True
    if column_type == "float":
        return kind in ("int", "float")
    return kind == column_type


def _convert(column_type: str, value: str) -> Any:
    if column_type == "bool":
        return value.lower() == "true"
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    return value


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(first_line, row)`` for every non-blank CSV record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records: list[tuple[int, list[str]]] = []
    previous_line = 0
    try:
        for row in reader:
            start = previous_line + 1
            previous_line = reader.line_num
            if row:
                records.append((start, row))
    except csv.Error as exc:
        raise ValueError(f"malformed CSV near line {reader.line_num}: {exc}") from exc
    return records


def profile_csv(
    text: str,
    *,
    delimiter: str = ",",
    null_threshold: float = 0.5,
) -> dict[str, Any]:
    """Profile CSV ``text`` whose first non-blank record is the header.

    Returns a dict with ``row_count``, ``column_count``, ``columns`` (one dict
    per header column, in column order: ``index``, ``name``, ``type``,
    ``null_count``, ``null_rate``, ``distinct_count``, ``min``, ``max``) and
    ``anomalies`` (``ragged_rows``, ``duplicate_headers``,
    ``high_null_columns``, ``type_drift_rows``).

    Raises ``TypeError`` if ``text`` is not a ``str``, ``ValueError`` for a
    delimiter that is not a single character, a ``null_threshold`` outside
    ``[0, 1]`` or malformed CSV.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if not isinstance(delimiter, str) or len(delimiter) != 1:
        raise ValueError("delimiter must be a single character")
    if (
        isinstance(null_threshold, bool)
        or not isinstance(null_threshold, (int, float))
        or not 0 <= null_threshold <= 1
    ):
        raise ValueError("null_threshold must be a number between 0 and 1")

    records = _read_records(text, delimiter)
    anomalies: dict[str, list[dict[str, Any]]] = {
        "ragged_rows": [],
        "duplicate_headers": [],
        "high_null_columns": [],
        "type_drift_rows": [],
    }
    if not records:
        return {
            "row_count": 0,
            "column_count": 0,
            "columns": [],
            "anomalies": anomalies,
        }

    header_line, header_row = records[0]
    names = [name.strip() for name in header_row]
    data = records[1:]
    width = len(names)

    for line, row in data:
        if len(row) != width:
            anomalies["ragged_rows"].append(
                {"line": line, "expected": width, "actual": len(row)}
            )

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(names):
        positions.setdefault(name, []).append(index)
    for name, indices in positions.items():
        if len(indices) > 1:
            anomalies["duplicate_headers"].append(
                {"name": name, "line": header_line, "indices": indices}
            )

    columns: list[dict[str, Any]] = []
    for index, name in enumerate(names):
        cells = [
            (line, row[index].strip() if index < len(row) else "")
            for line, row in data
        ]
        nonnull = [(line, value) for line, value in cells if value != ""]
        kinds = [_kind(value) for _, value in nonnull]
        column_type = _column_type(kinds)

        valid: list[Any] = []
        for (line, value), kind in zip(nonnull, kinds):
            if _compatible(column_type, kind):
                valid.append(_convert(column_type, value))
            else:
                anomalies["type_drift_rows"].append(
                    {
                        "line": line,
                        "column": name,
                        "index": index,
                        "value": value,
                        "expected_type": column_type,
                        "actual_type": kind,
                    }
                )

        null_count = len(cells) - len(nonnull)
        null_rate = round(null_count / len(data), 6) if data else 0.0
        if data and null_rate >= null_threshold:
            anomalies["high_null_columns"].append(
                {"name": name, "index": index, "null_rate": null_rate}
            )

        columns.append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({value for _, value in nonnull}),
                "min": min(valid) if valid else None,
                "max": max(valid) if valid else None,
            }
        )

    return {
        "row_count": len(data),
        "column_count": width,
        "columns": columns,
        "anomalies": anomalies,
    }
