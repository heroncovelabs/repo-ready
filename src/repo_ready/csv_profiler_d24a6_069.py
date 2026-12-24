"""Profile CSV text: per-column types, null rates, bounds and data-quality anomalies.

The profiler uses only the Python standard library (:mod:`csv`, :mod:`re`,
:mod:`json`).  Cell types are inferred in this order: ``bool`` (``true`` /
``false``, case-insensitive), ``int``, ``float``, ``iso_date`` (``YYYY-MM-DD``)
and ``string``.  Empty or whitespace-only cells are nulls.

Anomalies reported (every ``line`` is the 1-based physical line where the
record starts):

* ``ragged_row``: a data row whose cell count differs from the header.
* ``duplicate_header``: a header name that appears more than once.
* ``high_null_column``: a column whose null rate is above the threshold.
* ``type_drift``: a non-null cell whose type differs from the column's
  dominant type (``int`` cells are compatible with a ``float`` column).

Blank lines are skipped.  Missing trailing cells of a short row count as nulls.
The report is deterministic and JSON-serializable.
"""

from __future__ import annotations

import csv
import datetime
import io
import json
import re

__all__ = ["profile_csv"]

_TYPE_ORDER = ("bool", "int", "float", "iso_date", "string")

_INT_RE = re.compile(r"[+-]?[0-9]+\Z")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\Z")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}\Z")
_SNIFF_DELIMITERS = ",;\t|"


def _cell_type(value: str) -> str:
    """Return the inferred type of a non-null, stripped cell."""
    if value.lower() in ("true", "false"):
        return "bool"
    if _INT_RE.match(value):
        return "int"
    if _FLOAT_RE.match(value):
        return "float"
    if _DATE_RE.match(value):
        try:
            datetime.date.fromisoformat(value)
            return "iso_date"
        except ValueError:
            return "string"
    return "string"


def _column_type(types: list[str]) -> str:
    """Return the column type for the non-null cell types of one column."""
    if not types:
        return "string"
    kinds = set(types)
    if len(kinds) == 1:
        return types[0]
    if kinds <= {"int", "float"}:
        return "float"
    return "string"


def _sniff_delimiter(text: str) -> str:
    """Return the delimiter detected by :class:`csv.Sniffer`, or ``","``."""
    try:
        return csv.Sniffer().sniff(text[:4096], delimiters=_SNIFF_DELIMITERS).delimiter
    except csv.Error:
        return ","


def _bounds(column_type: str, typed: list[tuple[int, str, str]]) -> tuple[object, object]:
    """Return ``(min, max)`` of the non-null values of a column."""
    if not typed:
        return None, None
    if column_type in ("int", "float"):
        conv = int if column_type == "int" else float
        nums = [conv(value) for _, value, _ in typed]
        return min(nums), max(nums)
    if column_type == "bool":
        flags = [value.lower() == "true" for _, value, _ in typed]
        return min(flags), max(flags)
    values = [value for _, value, _ in typed]
    return min(values), max(values)


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = 0.5,
) -> dict:
    """Profile CSV ``text`` and return a JSON-serializable report.

    The report has the keys ``dialect`` (``{"delimiter", "quotechar"}``),
    ``row_count`` (data rows, header and blank lines excluded), ``columns``
    (in header order, each with ``index``, ``name``, ``type``, ``null_count``,
    ``null_rate``, ``distinct_count``, ``min`` and ``max``) and ``anomalies``
    (sorted by line, then type).

    ``delimiter`` defaults to a sniffed choice among ``,;<tab>|`` falling back to
    ``,``.  ``high_null_threshold`` is the null rate above which a column is
    flagged, and must be within ``[0, 1]``.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if delimiter is not None and (not isinstance(delimiter, str) or len(delimiter) != 1):
        raise ValueError("delimiter must be a single character")
    if (
        isinstance(high_null_threshold, bool)
        or not isinstance(high_null_threshold, (int, float))
        or not 0 <= high_null_threshold <= 1
    ):
        raise ValueError("high_null_threshold must be a number between 0 and 1")

    dialect_delimiter = delimiter if delimiter is not None else _sniff_delimiter(text)
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=dialect_delimiter)

    records: list[tuple[int, list[str]]] = []
    prev_line = 0
    for row in reader:
        start = prev_line + 1
        prev_line = reader.line_num
        if row:
            records.append((start, row))

    anomalies: list[dict] = []
    if records:
        header_line, header_row = records[0]
        data = records[1:]
    else:
        header_line, header_row, data = 1, [], []

    names = [cell.strip() for cell in header_row]
    row_count = len(data)

    occurrences: dict[str, list[int]] = {}
    for index, name in enumerate(names):
        occurrences.setdefault(name, []).append(index)
    for name, indices in occurrences.items():
        if len(indices) > 1:
            anomalies.append(
                {
                    "type": "duplicate_header",
                    "line": header_line,
                    "name": name,
                    "indices": indices,
                }
            )

    for line, row in data:
        if len(row) != len(names):
            anomalies.append(
                {
                    "type": "ragged_row",
                    "line": line,
                    "expected": len(names),
                    "actual": len(row),
                }
            )

    columns: list[dict] = []
    for index, name in enumerate(names):
        cells = [
            (line, row[index].strip() if index < len(row) else "")
            for line, row in data
        ]
        typed = [(line, value, _cell_type(value)) for line, value in cells if value]
        null_count = len(cells) - len(typed)
        types = [kind for _, _, kind in typed]
        column_type = _column_type(types)

        if column_type != "string":
            dominant = column_type
        elif types:
            counted = ["float" if t == "int" and "float" in types else t for t in types]
            dominant = max(sorted(set(counted), key=_TYPE_ORDER.index), key=counted.count)
        else:
            dominant = None

        if dominant is not None:
            for line, value, kind in typed:
                if kind != dominant and not (dominant == "float" and kind == "int"):
                    anomalies.append(
                        {
                            "type": "type_drift",
                            "line": line,
                            "index": index,
                            "column": name,
                            "expected": dominant,
                            "actual": kind,
                            "value": value,
                        }
                    )

        null_rate = null_count / row_count if row_count else 0.0
        if null_rate > high_null_threshold:
            anomalies.append(
                {
                    "type": "high_null_column",
                    "line": header_line,
                    "index": index,
                    "column": name,
                    "null_rate": round(null_rate, 6),
                }
            )

        low, high = _bounds(column_type, typed)
        columns.append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "null_count": null_count,
                "null_rate": round(null_rate, 6),
                "distinct_count": len({value for _, value, _ in typed}),
                "min": low,
                "max": high,
            }
        )

    anomalies.sort(key=lambda a: (a["line"], a["type"], json.dumps(a, sort_keys=True)))
    return {
        "dialect": {"delimiter": dialect_delimiter, "quotechar": '"'},
        "row_count": row_count,
        "columns": columns,
        "anomalies": anomalies,
    }
