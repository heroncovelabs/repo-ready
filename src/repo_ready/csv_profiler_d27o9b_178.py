"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

``profile_csv`` takes CSV text and returns a plain, JSON-serializable
:class:`dict` describing:

- the dialect (delimiter), detected from the text unless given explicitly;
- for every header column, in header order: the inferred type (``int``,
  ``float``, ``bool``, ``iso_date`` or ``string``), null count and rate,
  distinct count, and min/max bounds of the conforming values;
- anomalies: ragged rows, duplicate header names, high-null columns and
  type-drift cells, each with exact 1-based physical line numbers.

Only the standard :mod:`csv` module is used.

Typing rules
------------
A cell is *null* when it is empty or whitespace-only; cells missing from a
short (ragged) row are null too.  Non-null cells are classified as ``bool``
(``true``/``false``, any case), ``int``, ``float`` (finite decimals only),
``iso_date`` (``YYYY-MM-DD`` that is a real calendar date) or ``string``.

The dominant type of a column is the most common type among its non-null
cells.  Once a column holds a float, its int cells count as float.  Ties are
resolved towards the more general type (``string`` first, then ``iso_date``,
``bool``, ``float``, ``int``).  Every non-null cell whose type differs from the
dominant type is type drift and is reported with its line.  A column without
any non-null cell is reported as ``string``.

Line numbers are physical 1-based line numbers of the record start in the
input text; a quoted field spanning several lines does not shift later rows.
Blank lines are not records and are skipped.
"""

from __future__ import annotations

import csv
import datetime as _datetime
import io
import math
import re
from collections import Counter
from typing import Any

__all__ = ["profile_csv"]

_BOM = "\ufeff"
_CANDIDATE_DELIMITERS = (",", ";", "\t", "|")
_TYPE_TIE_ORDER = ("string", "iso_date", "bool", "float", "int")
_INT_RE = re.compile(r"[+-]?[0-9]+")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+\.[0-9]*|\.[0-9]+|[0-9]+)(?:[eE][+-]?[0-9]+)?")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_BOOL_VALUES = frozenset({"true", "false"})


def _classify(value: str) -> str:
    """Return the type of a stripped, non-empty cell value."""
    if value.lower() in _BOOL_VALUES:
        return "bool"
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value) and math.isfinite(float(value)):
        return "float"
    if _DATE_RE.fullmatch(value):
        try:
            _datetime.date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _sniff_delimiter(text: str) -> str:
    """Pick the candidate delimiter giving the most consistent record widths.

    Score, in order: the first record is wider than one field, the number of
    records with the same width as the first record, then candidate order
    (``,`` wins ties).
    """
    best_key: tuple[bool, int, int] | None = None
    best = ","
    for index, delimiter in enumerate(_CANDIDATE_DELIMITERS):
        records = [
            fields
            for fields in csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
            if not _is_blank(fields)
        ]
        if not records:
            return ","
        width = len(records[0])
        consistent = sum(1 for fields in records if len(fields) == width)
        key = (width > 1, consistent, -index)
        if best_key is None or key > best_key:
            best_key = key
            best = delimiter
    return best


def _is_blank(fields: list[str]) -> bool:
    """A record is blank when it is empty or a single whitespace-only field."""
    return not fields or (len(fields) == 1 and fields[0].strip() == "")


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records: list[tuple[int, list[str]]] = []
    while True:
        start = reader.line_num + 1
        try:
            fields = next(reader)
        except StopIteration:
            break
        if not _is_blank(fields):
            records.append((start, fields))
    return records


def _resolve_type(counts: Counter[str]) -> str:
    """Most common type; ties go to the more general type."""
    if not counts:
        return "string"
    return max(
        counts,
        key=lambda t: (counts[t], -_TYPE_TIE_ORDER.index(t)),
    )


def _profile_column(
    index: int,
    name: str,
    cells: list[tuple[int, str | None]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Profile one column. ``cells`` is ``(line, stripped value or None)``."""
    null_count = 0
    typed: list[tuple[int, str, str]] = []  # (line, value, raw type)
    for line, value in cells:
        if value is None or value == "":
            null_count += 1
        else:
            typed.append((line, value, _classify(value)))

    # Int cells count as float once the column holds a float.
    has_float = any(raw == "float" for _, _, raw in typed)
    effective = [
        (line, value, raw, "float" if has_float and raw == "int" else raw)
        for line, value, raw in typed
    ]
    dominant = _resolve_type(Counter(eff for *_, eff in effective))

    drift: list[dict[str, Any]] = []
    conforming: list[tuple[str, str]] = []  # (value, effective type)
    for line, value, raw, eff in effective:
        if eff != dominant:
            drift.append(
                {
                    "line": line,
                    "column": name,
                    "index": index,
                    "value": value,
                    "type": raw,
                    "expected_type": dominant,
                }
            )
        else:
            conforming.append((value, eff))

    min_value: Any = None
    max_value: Any = None
    if conforming and dominant in ("int", "float"):
        numbers = [int(v) if dominant == "int" else float(v) for v, _ in conforming]
        min_value, max_value = min(numbers), max(numbers)
    elif conforming and dominant in ("iso_date", "string"):
        texts = [v for v, _ in conforming]
        min_value, max_value = min(texts), max(texts)

    rows = len(cells)
    column = {
        "index": index,
        "name": name,
        "type": dominant,
        "null_count": null_count,
        "null_rate": (null_count / rows) if rows else 0.0,
        "distinct_count": len({value for _, value, _ in typed}),
        "min": min_value,
        "max": max_value,
        "drift_count": len(drift),
    }
    return column, drift


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = 0.5,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report.

    ``delimiter`` overrides dialect detection.  A column is high-null when its
    null rate is at least ``high_null_threshold`` (a fraction in ``[0, 1]``).
    Columns with no data rows have a null rate of ``0.0``.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if not 0.0 <= high_null_threshold <= 1.0:
        raise ValueError("high_null_threshold must be within [0, 1]")
    if delimiter is not None and (not isinstance(delimiter, str) or len(delimiter) != 1):
        raise ValueError("delimiter must be a single character")

    text = text[1:] if text.startswith(_BOM) else text
    chosen = delimiter if delimiter is not None else _sniff_delimiter(text)
    records = _read_records(text, chosen)
    dialect = {"delimiter": chosen, "quotechar": '"'}

    if not records:
        return {
            "dialect": dialect,
            "header_line": None,
            "row_count": 0,
            "column_count": 0,
            "columns": [],
            "anomalies": {
                "ragged_rows": [],
                "duplicate_headers": [],
                "high_null_columns": [],
                "type_drift": [],
            },
        }

    header_line, header = records[0]
    data = records[1:]
    width = len(header)

    ragged_rows: list[dict[str, Any]] = []
    for line, fields in data:
        if len(fields) != width:
            ragged_rows.append(
                {"line": line, "expected_columns": width, "actual_columns": len(fields)}
            )

    columns: list[dict[str, Any]] = []
    drift: list[dict[str, Any]] = []
    for col in range(width):
        cells = [
            (line, fields[col].strip() if col < len(fields) else None)
            for line, fields in data
        ]
        column, column_drift = _profile_column(col + 1, header[col], cells)
        columns.append(column)
        drift.extend(column_drift)
    drift.sort(key=lambda d: (d["line"], d["index"]))

    positions: dict[str, list[int]] = {}
    for col, name in enumerate(header, start=1):
        positions.setdefault(name, []).append(col)
    duplicate_headers = [
        {"name": name, "columns": cols, "line": header_line}
        for name, cols in positions.items()
        if len(cols) > 1
    ]

    high_null_columns = [
        {"index": c["index"], "name": c["name"], "null_rate": c["null_rate"]}
        for c in columns
        if data and c["null_rate"] >= high_null_threshold
    ]

    return {
        "dialect": dialect,
        "header_line": header_line,
        "row_count": len(data),
        "column_count": width,
        "columns": columns,
        "anomalies": {
            "ragged_rows": ragged_rows,
            "duplicate_headers": duplicate_headers,
            "high_null_columns": high_null_columns,
            "type_drift": drift,
        },
    }
