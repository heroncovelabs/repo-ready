"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

Pure standard library (:mod:`csv`, :mod:`datetime`, :mod:`re`).  The public
entry point is :func:`profile_csv_text`, which takes CSV text and returns a
JSON-serializable dict with:

- ``dialect``: the delimiter, quote character and line terminator inferred
  with :class:`csv.Sniffer` (falls back to ``,`` / ``"`` when sniffing fails);
- ``columns``: one entry per header column, in header order, each with the
  inferred ``type`` (``int``, ``float``, ``bool``, ``iso_date`` or ``string``),
  ``null_count``, ``null_rate``, ``distinct_count``, and ``min``/``max`` bounds
  (``None`` when the column has no non-null values);
- ``anomalies``: ragged rows, duplicate header names, high-null columns and
  type-drift rows, each carrying an exact 1-based ``line`` number.

Line numbers are physical file lines (a quoted field spanning several lines
still advances the count correctly, because the row's start line is tracked
from the reader's ``line_num`` before each record is read).

Type inference is value based and deterministic: a column is ``int`` if every
non-null value parses as an integer, ``float`` if every value parses as a
number, ``bool`` if every value is one of true/false/yes/no/1/0 (case
insensitive), ``iso_date`` if every value is a YYYY-MM-DD date, otherwise
``string``.  Types are tried in the order int, float, bool, iso_date, so the
most specific type that fits every non-null value wins; a column with no
non-null values is ``string``.

Type drift: the dominant type of a column is the most specific non-string type
that fits at least ``DRIFT_THRESHOLD`` of its non-null values.  Every row whose
non-null value does not fit the dominant type is reported with its line
number.  A column with no dominant type reports no drift.
"""

from __future__ import annotations

import csv
import io
import re
from collections import Counter
from collections.abc import Iterable
from datetime import date
from typing import Any

__all__ = [
    "COLUMN_TYPES",
    "DEFAULT_HIGH_NULL_RATE",
    "DRIFT_THRESHOLD",
    "profile_csv_text",
]

#: Column types from most to least specific (``string`` is the fallback).
COLUMN_TYPES = ("int", "float", "bool", "iso_date", "string")

#: A column whose null rate is strictly above this value is reported.
DEFAULT_HIGH_NULL_RATE = 0.5

#: Minimum share of non-null values a non-string type needs to be dominant.
DRIFT_THRESHOLD = 0.8

_NULL_TOKENS = frozenset({"", "null", "na", "n/a", "none", "nan"})
_BOOL_TOKENS = frozenset({"true", "false", "yes", "no"})
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _is_null(value: str) -> bool:
    return value.strip().lower() in _NULL_TOKENS


def _fits(value: str, kind: str) -> bool:
    text = value.strip()
    if kind == "int":
        return bool(_INT_RE.fullmatch(text))
    if kind == "float":
        return bool(_FLOAT_RE.fullmatch(text))
    if kind == "bool":
        return text.lower() in _BOOL_TOKENS
    if kind == "iso_date":
        if not _DATE_RE.fullmatch(text):
            return False
        try:
            date.fromisoformat(text)
        except ValueError:
            return False
        return True
    return True


def _column_type(values: list[str]) -> str:
    """Most specific type that fits every non-null value (``string`` fallback)."""
    present = [v for v in values if not _is_null(v)]
    if not present:
        return "string"
    for kind in COLUMN_TYPES[:-1]:
        if all(_fits(v, kind) for v in present):
            return kind
    return "string"


def _dominant_type(values: list[str]) -> str | None:
    """Most specific non-string type fitting at least DRIFT_THRESHOLD of values."""
    present = [v for v in values if not _is_null(v)]
    if not present:
        return None
    for kind in COLUMN_TYPES[:-1]:
        share = sum(_fits(v, kind) for v in present) / len(present)
        if share >= DRIFT_THRESHOLD:
            return kind
    return None


def _sort_key(value: Any, kind: str) -> Any:
    text = value.strip()
    if kind == "int":
        return int(text)
    if kind == "float":
        return float(text)
    if kind == "bool":
        return text.lower() == "true"
    if kind == "iso_date":
        return date.fromisoformat(text)
    return text


def _bounds(values: list[str], kind: str) -> tuple[Any, Any]:
    present = [v for v in values if not _is_null(v)]
    if not present:
        return None, None
    if kind == "bool":
        keys = [v.strip().lower() in ("true", "yes") for v in present]
        lo, hi = min(keys), max(keys)
        return ("true" if lo else "false"), ("true" if hi else "false")
    keyed = [(_sort_key(v, kind), v.strip()) for v in present]
    return min(keyed)[1], max(keyed)[1]


def _json_number(value: str, kind: str) -> Any:
    """Return bounds as JSON-friendly values: numbers for int/float, ISO text otherwise."""
    if kind == "int":
        return int(value)
    if kind == "float":
        return float(value)
    return value


def _sniff_dialect(text: str) -> dict[str, str]:
    try:
        sniffed = csv.Sniffer().sniff(text[:4096], delimiters=",;\t|")
        delimiter = sniffed.delimiter
        quotechar = sniffed.quotechar
    except csv.Error:
        delimiter, quotechar = ",", '"'
    terminator = "\r\n" if "\r\n" in text else "\n"
    return {"delimiter": delimiter, "quotechar": quotechar, "lineterminator": terminator}


def _read_records(text: str, delimiter: str, quotechar: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(
        io.StringIO(text, newline=""), delimiter=delimiter, quotechar=quotechar
    )
    records: list[tuple[int, list[str]]] = []
    while True:
        start = reader.line_num + 1
        try:
            fields = next(reader)
        except StopIteration:
            break
        if not fields or all(not f.strip() for f in fields):
            continue
        records.append((start, fields))
    return records


def profile_csv_text(
    text: str,
    *,
    high_null_rate: float = DEFAULT_HIGH_NULL_RATE,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report.

    The first non-blank record is the header.  Raises :class:`ValueError` when
    ``text`` is not a ``str``, when ``high_null_rate`` is outside ``[0, 1]``, or
    when the header contains an empty column name.
    """
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    if isinstance(high_null_rate, bool) or not isinstance(high_null_rate, (int, float)):
        raise ValueError("high_null_rate must be a number")
    if not 0.0 <= float(high_null_rate) <= 1.0:
        raise ValueError("high_null_rate must be between 0 and 1")

    dialect = _sniff_dialect(text)
    records = _read_records(text, dialect["delimiter"], dialect["quotechar"])
    if not records:
        return {
            "dialect": dialect,
            "row_count": 0,
            "column_count": 0,
            "columns": [],
            "anomalies": [],
        }

    header_line, header = records[0]
    header = [h.strip() for h in header]
    if any(not h for h in header):
        raise ValueError(f"header on line {header_line} has an empty column name")
    width = len(header)
    anomalies: list[dict[str, Any]] = []

    # Duplicate header names: report each repeated name once, on the header line.
    counts = Counter(header)
    for name in header:
        if counts[name] > 1:
            anomalies.append({"kind": "duplicate_header", "line": header_line, "column": name})
            counts[name] = 0  # report each duplicated name once

    body = records[1:]
    columns_values: list[list[str]] = [[] for _ in header]
    line_of_row: list[int] = []
    for line, fields in body:
        if len(fields) != width:
            anomalies.append(
                {
                    "kind": "ragged_row",
                    "line": line,
                    "expected": width,
                    "actual": len(fields),
                }
            )
            continue
        line_of_row.append(line)
        for idx, value in enumerate(fields):
            columns_values[idx].append(value)

    row_count = len(line_of_row)
    columns: list[dict[str, Any]] = []
    for idx, name in enumerate(header):
        values = columns_values[idx]
        kind = _column_type(values)
        nulls = sum(_is_null(v) for v in values)
        null_rate = round(nulls / row_count, 6) if row_count else 0.0
        present = {v.strip() for v in values if not _is_null(v)}
        low, high = _bounds(values, kind)
        columns.append(
            {
                "name": name,
                "index": idx,
                "type": kind,
                "null_count": nulls,
                "null_rate": null_rate,
                "distinct_count": len(present),
                "min": _json_number(low, kind) if low is not None else None,
                "max": _json_number(high, kind) if high is not None else None,
            }
        )
        if row_count and null_rate > high_null_rate:
            anomalies.append(
                {"kind": "high_null", "line": header_line, "column": name, "null_rate": null_rate}
            )

    # Type drift: rows whose value does not fit the dominant type of the column.
    for idx, name in enumerate(header):
        values = columns_values[idx]
        dominant = _dominant_type(values)
        if dominant is None:
            continue
        for line, value in zip(line_of_row, values):
            if not _is_null(value) and not _fits(value, dominant):
                anomalies.append(
                    {
                        "kind": "type_drift",
                        "line": line,
                        "column": name,
                        "expected": dominant,
                        "value": value.strip(),
                    }
                )

    anomalies.sort(key=lambda a: (a["line"], a["kind"], a.get("column", "")))
    return {
        "dialect": dialect,
        "row_count": row_count,
        "column_count": width,
        "columns": columns,
        "anomalies": anomalies,
    }
