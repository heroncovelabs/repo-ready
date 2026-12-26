"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

Pure standard library (``csv``, ``datetime``, ``io``).  :func:`profile_csv`
takes CSV text and returns a JSON-serializable report dictionary with:

- ``dialect``: the detected delimiter, quote character and line terminator
  style, chosen from a fixed candidate set so the result is deterministic;
- ``columns``: one entry per header column, in header order, with the
  inferred ``type`` (``int``, ``float``, ``bool``, ``iso_date`` or
  ``string``), ``null_count``, ``null_rate``, ``distinct_count``, and
  ``min``/``max`` bounds for numeric and date columns;
- ``anomalies``: ragged rows, duplicate header names, high-null columns and
  type-drift rows, each carrying an exact 1-based ``line`` number.

Empty cells are nulls.  A column's type is the narrowest of the five types
that accepts every non-null value; a column with no non-null values is
``string``.  Type drift is a row whose value for a column does not match the
type inferred for that column.
"""

from __future__ import annotations

import csv
import io
from datetime import date
from typing import Any

__all__ = [
    "COLUMN_TYPES",
    "DEFAULT_HIGH_NULL_RATE",
    "profile_csv",
]

#: Column types, from narrowest to broadest.
COLUMN_TYPES = ("bool", "int", "float", "iso_date", "string")

#: A column whose null rate is at least this value is reported as high-null.
DEFAULT_HIGH_NULL_RATE = 0.5

_DELIMITERS = (",", ";", "\t", "|")
_QUOTECHARS = ('"', "'")
_BOOL_VALUES = frozenset({"true", "false", "yes", "no", "t", "f", "y", "n"})


def _sniff_dialect(text: str) -> dict[str, str]:
    """Pick delimiter and quote char from a fixed candidate set.

    The delimiter is the candidate that splits the first non-empty line into
    the most fields; ties go to the earlier candidate in ``_DELIMITERS``.
    """
    first = next((ln for ln in text.splitlines() if ln.strip()), "")
    delimiter = max(_DELIMITERS, key=lambda d: (first.count(d), -_DELIMITERS.index(d)))
    quotechar = '"'
    if '"' not in text and "'" in text:
        quotechar = "'"
    if "\r\n" in text:
        terminator = "CRLF"
    elif "\n" in text:
        terminator = "LF"
    elif "\r" in text:
        terminator = "CR"
    else:
        terminator = "none"
    return {
        "delimiter": delimiter,
        "quotechar": quotechar,
        "line_terminator": terminator,
    }


def _is_int(value: str) -> bool:
    body = value[1:] if value[:1] in ("+", "-") else value
    return body.isdigit() and body.isascii()


def _is_float(value: str) -> bool:
    try:
        float(value)
    except ValueError:
        return False
    return value.strip().lower() not in ("nan", "inf", "-inf", "+inf", "infinity",
                                         "-infinity", "+infinity")


def _is_bool(value: str) -> bool:
    return value.lower() in _BOOL_VALUES


def _is_iso_date(value: str) -> bool:
    if len(value) != 10 or value[4] != "-" or value[7] != "-":
        return False
    try:
        date.fromisoformat(value)
    except ValueError:
        return False
    return True


_CHECKS = {
    "bool": _is_bool,
    "int": _is_int,
    "float": _is_float,
    "iso_date": _is_iso_date,
}


def _value_type(value: str) -> str:
    """Return the narrowest type that accepts ``value`` (``string`` otherwise)."""
    for name in ("bool", "int", "float", "iso_date"):
        if _CHECKS[name](value):
            return name
    return "string"


def _bounds(values: list[str], kind: str) -> tuple[Any, Any]:
    """Return ``(min, max)`` of ``values`` typed as ``kind``; ``None`` if untyped.

    ISO dates compare correctly as strings, so they stay as their text.
    """
    if kind in ("bool", "string") or not values:
        return None, None
    if kind == "int":
        typed: list[Any] = [int(v) for v in values]
    elif kind == "float":
        typed = [float(v) for v in values]
    else:
        typed = list(values)
    return min(typed), max(typed)


def _accepts(column_type: str, value_type: str) -> bool:
    """Return True when a value of ``value_type`` fits ``column_type``.

    ``int`` values fit ``float`` columns and every value fits ``string``.
    """
    if column_type == "string":
        return True
    if column_type == "float":
        return value_type in ("int", "float")
    return value_type == column_type


def _column_type(values: list[str]) -> str:
    """Return the most common narrow type among ``values``.

    Ties go to the broader type (later in ``COLUMN_TYPES``) so that a mixed
    column is not labelled by its narrowest minority.  No values gives
    ``string``.
    """
    if not values:
        return "string"
    counts: dict[str, int] = {}
    for value in values:
        kind = _value_type(value)
        counts[kind] = counts.get(kind, 0) + 1
    # Ints and floats together form a float column: 1 and 2.5 are both numbers.
    if set(counts) <= {"int", "float"} and "float" in counts:
        return "float"
    return max(counts, key=lambda t: (counts[t], COLUMN_TYPES.index(t)))


def _read_records(text: str, dialect: dict[str, str]) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, record)`` pairs; blank lines are skipped.

    ``start_line`` is the 1-based physical line on which the record begins,
    so a quoted field spanning several lines is reported where it starts.
    """
    reader = csv.reader(
        io.StringIO(text, newline=""),
        delimiter=dialect["delimiter"],
        quotechar=dialect["quotechar"],
    )
    records: list[tuple[int, list[str]]] = []
    previous = 0
    for record in reader:
        start = previous + 1
        previous = reader.line_num
        # A line holding only whitespace parses as one blank field; treat it as
        # blank.  Multi-field records such as ",," are real rows of nulls.
        if record and not (len(record) == 1 and not record[0].strip()):
            records.append((start, record))
    return records


def _empty_report(dialect: dict[str, str]) -> dict[str, Any]:
    return {"dialect": dialect, "rows": 0, "columns": [], "anomalies": []}


def profile_csv(text: str, *, high_null_rate: float = DEFAULT_HIGH_NULL_RATE) -> dict[str, Any]:
    """Profile CSV ``text`` and return a JSON-serializable report.

    The first non-blank record is the header.  Only well-formed rows (those
    with as many fields as the header) feed the column statistics; ragged rows
    are reported and excluded.  Values are stripped of surrounding whitespace
    before typing; empty values are nulls.

    Raises :class:`TypeError` when ``text`` is not a ``str`` and
    :class:`ValueError` when ``high_null_rate`` is not within ``[0, 1]``.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")
    if isinstance(high_null_rate, bool) or not isinstance(high_null_rate, (int, float)):
        raise TypeError("high_null_rate must be a number")
    if not 0 <= high_null_rate <= 1:
        raise ValueError(f"high_null_rate must be within [0, 1], got {high_null_rate!r}")

    dialect = _sniff_dialect(text)
    records = _read_records(text, dialect)
    if not records:
        return _empty_report(dialect)

    header_line, header_raw = records[0]
    header = [name.strip() for name in header_raw]
    width = len(header)
    anomalies: list[dict[str, Any]] = []

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header, start=1):
        positions.setdefault(name, []).append(index)
    for name, columns in positions.items():
        if len(columns) > 1:
            anomalies.append({
                "kind": "duplicate_header",
                "line": header_line,
                "name": name,
                "columns": columns,
            })

    rows: list[tuple[int, list[str]]] = []
    for line, record in records[1:]:
        if len(record) != width:
            anomalies.append({
                "kind": "ragged_row",
                "line": line,
                "expected": width,
                "actual": len(record),
            })
        else:
            rows.append((line, [cell.strip() for cell in record]))

    row_count = len(rows)
    columns: list[dict[str, Any]] = []
    for index, name in enumerate(header):
        cells = [row[index] for _, row in rows]
        present = [c for c in cells if c != ""]
        kind = _column_type(present)
        accepted = [c for c in present if _accepts(kind, _value_type(c))]
        low, high = _bounds(accepted, kind)
        null_count = len(cells) - len(present)
        null_rate = round(null_count / row_count, 6) if row_count else 0.0
        columns.append({
            "index": index + 1,
            "name": name,
            "type": kind,
            "null_count": null_count,
            "null_rate": null_rate,
            "distinct_count": len(set(present)),
            "min": low,
            "max": high,
        })
        if row_count and null_rate >= high_null_rate:
            anomalies.append({
                "kind": "high_null",
                "line": header_line,
                "name": name,
                "null_rate": null_rate,
            })

    for line, row in rows:
        for index, value in enumerate(row):
            kind = columns[index]["type"]
            if value and not _accepts(kind, _value_type(value)):
                anomalies.append({
                    "kind": "type_drift",
                    "line": line,
                    "name": header[index],
                    "value": value,
                    "expected": kind,
                })

    return {
        "dialect": dialect,
        "rows": row_count,
        "columns": columns,
        "anomalies": anomalies,
    }
