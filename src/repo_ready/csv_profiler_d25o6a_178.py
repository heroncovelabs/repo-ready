"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

Pure standard library (:mod:`csv`, :mod:`datetime`, :mod:`re`).  The entry
point :func:`profile_csv` takes CSV *text* and returns a JSON-serializable
dict with:

- ``dialect``: the detected delimiter, quote character and line terminator
  style, chosen from a fixed candidate set so the result is deterministic;
- ``columns``: one entry per header column, in header order, with the
  inferred ``type`` (``int``, ``float``, ``bool``, ``iso_date`` or
  ``string``), ``null_count``, ``null_rate``, ``distinct_count`` and the
  ``min``/``max`` bounds of the non-null values (``None`` when there are
  none);
- ``anomalies``: ragged rows, duplicate header names, high-null columns and
  type-drift rows, each with an exact 1-based ``line`` number of the source
  text (the header is line 1).

Empty cells are nulls.  A column's type is the most common narrowest type of
its non-null values (ties go to the wider type); values that do not fit it
are type drift.
"""

from __future__ import annotations

import csv
import io
import re
from datetime import date
from typing import Any

__all__ = [
    "ANOMALY_KINDS",
    "COLUMN_TYPES",
    "DEFAULT_HIGH_NULL_RATE",
    "profile_csv",
]

#: Column types from narrowest to widest.
COLUMN_TYPES = ("bool", "int", "float", "iso_date", "string")

#: Anomaly kinds reported in the ``anomalies`` list.
ANOMALY_KINDS = ("ragged_row", "duplicate_header", "high_null_column", "type_drift")

#: A column whose null rate is strictly greater than this is high-null.
DEFAULT_HIGH_NULL_RATE = 0.5

_DELIMITERS = (",", ";", "\t", "|")
_BOOL_VALUES = frozenset({"true", "false", "yes", "no"})
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")


def _check_threshold(value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("high_null_rate must be a number")
    if not 0.0 <= value <= 1.0:
        raise ValueError("high_null_rate must be between 0 and 1")


def _detect_dialect(text: str) -> dict[str, Any]:
    """Pick the delimiter and line terminator deterministically.

    The delimiter is the candidate that appears most often in the header
    line; ties go to the first candidate in ``_DELIMITERS``.
    """
    first_line = text.splitlines()[0] if text else ""
    delimiter = max(_DELIMITERS, key=lambda d: (first_line.count(d), -_DELIMITERS.index(d)))
    if first_line.count(delimiter) == 0:
        delimiter = ","
    if "\r\n" in text:
        terminator = "CRLF"
    elif "\r" in text and "\n" not in text:
        terminator = "CR"
    elif "\n" in text:
        terminator = "LF"
    else:
        terminator = "none"
    return {"delimiter": delimiter, "quotechar": '"', "line_terminator": terminator}


def _is_iso_date(value: str) -> bool:
    if not _ISO_DATE_RE.match(value):
        return False
    try:
        date.fromisoformat(value)
    except ValueError:
        return False
    return True


def _fits(value: str, column_type: str) -> bool:
    """Return whether a non-null ``value`` is acceptable for ``column_type``."""
    if column_type == "string":
        return True
    if column_type == "bool":
        return value.lower() in _BOOL_VALUES
    if column_type == "int":
        return bool(_INT_RE.match(value))
    if column_type == "float":
        return bool(_FLOAT_RE.match(value)) or bool(_INT_RE.match(value))
    if column_type == "iso_date":
        return _is_iso_date(value)
    raise ValueError(f"unknown column type: {column_type!r}")



def _value_type(value: str) -> str:
    """Return the narrowest type of a single non-null value."""
    for column_type in COLUMN_TYPES[:-1]:
        if _fits(value, column_type):
            return column_type
    return "string"


def _dominant_type(values: list[str]) -> str:
    """Return the most common per-value type; ties go to the wider type.

    Ties favouring the wider type mean ``["1", "2.5"]`` is a float column
    with no drift, while ``["1", "2", "3", "x"]`` is an int column whose
    ``"x"`` is drift.
    """
    counts = {t: 0 for t in COLUMN_TYPES}
    for value in values:
        counts[_value_type(value)] += 1
    best = max(COLUMN_TYPES, key=lambda t: (counts[t], COLUMN_TYPES.index(t)))
    return best


def _typed(value: str, column_type: str) -> Any:
    """Convert a value that fits ``column_type`` to its comparable form."""
    if column_type == "bool":
        return value.lower() in ("true", "yes")
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    return value


def _bounds(values: list[str], column_type: str) -> tuple[Any, Any]:
    if not values:
        return None, None
    typed = [_typed(v, column_type) for v in values]
    return min(typed), max(typed)


def _column_report(
    index: int,
    name: str,
    cells: list[str],
    row_count: int,
    high_null_rate: float,
    anomalies: list[dict[str, Any]],
    line_numbers: list[int],
) -> dict[str, Any]:
    present = [c for c in cells if c != ""]
    null_count = len(cells) - len(present)
    column_type = _dominant_type(present) if present else "string"
    fitting: list[str] = []
    # Pair each cell with its own line before dropping nulls, so a null
    # earlier in the column cannot shift a drift report onto another line.
    for value, line in zip(cells, line_numbers):
        if value == "":
            continue
        if _fits(value, column_type):
            fitting.append(value)
        else:
            anomalies.append(
                {
                    "kind": "type_drift",
                    "line": line,
                    "column": name,
                    "detail": f"{value!r} does not fit inferred type {column_type}",
                }
            )
    low, high = _bounds(fitting, column_type)
    null_rate = round(null_count / row_count, 6) if row_count else 0.0
    if row_count and null_rate > high_null_rate:
        anomalies.append(
            {
                "kind": "high_null_column",
                "line": None,
                "column": name,
                "detail": f"null rate {null_rate} exceeds {high_null_rate}",
            }
        )
    return {
        "index": index,
        "name": name,
        "type": column_type,
        "null_count": null_count,
        "null_rate": null_rate,
        "distinct_count": len(set(present)),
        "min": low,
        "max": high,
    }


def profile_csv(
    text: str, *, high_null_rate: float = DEFAULT_HIGH_NULL_RATE
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic JSON-serializable report.

    The first non-blank record is the header (line 1 of the text when the
    text starts with it).  Blank lines are skipped.  Rows whose width differs
    from the header are reported as ``ragged_row`` and excluded from column
    statistics.  Raises :class:`TypeError` for non-string input and
    :class:`ValueError` for a ``high_null_rate`` outside ``[0, 1]``.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    _check_threshold(high_null_rate)

    dialect = _detect_dialect(text)
    reader = csv.reader(io.StringIO(text), delimiter=dialect["delimiter"], quotechar='"')
    anomalies: list[dict[str, Any]] = []
    header: list[str] | None = None
    header_line = 0
    rows: list[tuple[int, list[str]]] = []
    while True:
        start = reader.line_num + 1
        try:
            record = next(reader)
        except StopIteration:
            break
        if not record:
            continue
        if header is None:
            header = [cell.strip() for cell in record]
            header_line = start
            continue
        rows.append((start, [cell.strip() for cell in record]))

    if header is None:
        return {
            "dialect": dialect,
            "row_count": 0,
            "column_count": 0,
            "columns": [],
            "anomalies": [],
        }

    seen: dict[str, int] = {}
    for name in header:
        seen[name] = seen.get(name, 0) + 1
    for name in header:
        if seen[name] > 1:
            anomalies.append(
                {
                    "kind": "duplicate_header",
                    "line": header_line,
                    "column": name,
                    "detail": f"header name {name!r} appears {seen[name]} times",
                }
            )
            seen[name] = 0  # report each duplicated name once

    good: list[tuple[int, list[str]]] = []
    for line, cells in rows:
        if len(cells) != len(header):
            anomalies.append(
                {
                    "kind": "ragged_row",
                    "line": line,
                    "column": None,
                    "detail": f"expected {len(header)} fields, found {len(cells)}",
                }
            )
        else:
            good.append((line, cells))

    columns = []
    for index, name in enumerate(header):
        cells = [cells[index] for _, cells in good]
        line_numbers = [line for line, _ in good]
        columns.append(
            _column_report(
                index, name, cells, len(good), high_null_rate, anomalies, line_numbers
            )
        )

    anomalies.sort(key=lambda a: (a["line"] is None, a["line"] or 0, a["kind"], a["column"] or ""))
    return {
        "dialect": dialect,
        "row_count": len(good),
        "column_count": len(header),
        "columns": columns,
        "anomalies": anomalies,
    }
