"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

``profile_csv`` takes CSV text and returns a JSON-serializable mapping built
only from the stdlib ``csv`` module.  It reports:

* the dialect (delimiter and quote character) and where it came from;
* per column (in header order): inferred type, null count and rate, distinct
  count, min/max bounds, and the lines of type-drift cells;
* ragged rows (data rows whose field count differs from the header);
* duplicate header names, with their 1-based column positions;
* high-null columns (null rate at or above ``high_null_threshold``);
* every type-drift cell with its exact 1-based physical line number.

Type inference
--------------
A non-null cell (whitespace-only cells are null) is classified as ``bool``
(``true``/``false``, any case), ``int`` (optional sign and digits), ``float``
(finite decimal number, optionally with exponent), ``iso_date`` (``YYYY-MM-DD``
that is a real calendar date) or ``string``.

The column type is the most common type among its non-null cells.  Once a
column holds any float cell, int cells count as float.  Ties are broken by the
fixed order ``int, float, bool, iso_date, string``.  Every other non-null cell
is type drift and is reported with its line, even in short columns.

A missing cell in a ragged (short) row counts as null.  Extra cells in a long
row are outside the header and are not profiled; the row is reported as ragged.
Blank lines are skipped and are not data rows.

Output is a pure function of the input text and the keyword options.
"""

from __future__ import annotations

import csv
import datetime as _dt
import io
import math
import re
from collections import Counter
from typing import Any

INT = "int"
FLOAT = "float"
BOOL = "bool"
ISO_DATE = "iso_date"
STRING = "string"

TYPE_ORDER: tuple[str, ...] = (INT, FLOAT, BOOL, ISO_DATE, STRING)
DEFAULT_HIGH_NULL_THRESHOLD = 0.5
DEFAULT_DELIMITERS = ",;\t|"

_INT_RE = re.compile(r"[+-]?[0-9]+\Z")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\Z")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}\Z")


def _classify(value: str) -> tuple[str, Any]:
    """Return ``(type, parsed)`` for a non-null, stripped cell value."""
    if value.lower() in ("true", "false"):
        return BOOL, value.lower() == "true"
    if _INT_RE.match(value):
        try:
            return INT, int(value)
        except ValueError:  # absurdly long digit strings
            return STRING, value
    if _FLOAT_RE.match(value):
        number = float(value)
        if math.isfinite(number):
            return FLOAT, number
        return STRING, value
    if _DATE_RE.match(value):
        try:
            _dt.date.fromisoformat(value)
        except ValueError:
            return STRING, value
        return ISO_DATE, value
    return STRING, value


def _resolve_type(counts: Counter[str]) -> str | None:
    """Pick the dominant type; int counts as float once a float is present."""
    merged: Counter[str] = Counter()
    for kind, count in counts.items():
        if kind == INT and counts[FLOAT] > 0:
            merged[FLOAT] += count
        else:
            merged[kind] += count
    best: str | None = None
    for kind in TYPE_ORDER:
        if merged[kind] > 0 and (best is None or merged[kind] > merged[best]):
            best = kind
    return best


def _sniff_dialect(text: str, delimiter: str | None) -> tuple[str, str, str]:
    """Return ``(delimiter, quotechar, source)`` for the input text."""
    if delimiter is not None:
        if len(delimiter) != 1:
            raise ValueError("delimiter must be a single character")
        return delimiter, '"', "explicit"
    sample = text[:65536]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=DEFAULT_DELIMITERS)
    except csv.Error:
        return ",", '"', "default"
    return dialect.delimiter, dialect.quotechar or '"', "sniffed"


def _records(text: str, delimiter: str, quotechar: str):
    """Yield ``(start_line, fields)`` for each non-blank CSV record."""
    reader = csv.reader(
        io.StringIO(text, newline=""), delimiter=delimiter, quotechar=quotechar
    )
    previous_end = 0
    for fields in reader:
        start = previous_end + 1
        previous_end = reader.line_num
        if not fields:
            continue
        yield start, fields


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report.

    ``delimiter`` forces a single-character delimiter; when omitted it is
    sniffed from ``,;\\t|`` with a comma fallback.  Columns whose null rate is
    at or above ``high_null_threshold`` (0 to 1) are listed as high-null.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if isinstance(high_null_threshold, bool) or not isinstance(
        high_null_threshold, (int, float)
    ):
        raise TypeError("high_null_threshold must be a number")
    if not 0.0 <= high_null_threshold <= 1.0:
        raise ValueError("high_null_threshold must be between 0 and 1")

    delim, quote, source = _sniff_dialect(text, delimiter)
    dialect = {"delimiter": delim, "quotechar": quote, "source": source}

    header: list[str] = []
    header_line = 0
    rows: list[tuple[int, list[str]]] = []
    for start, fields in _records(text, delim, quote):
        if not header_line:
            header_line = start
            header = [name.strip() for name in fields]
            continue
        rows.append((start, fields))

    width = len(header)
    ragged_rows: list[dict[str, int]] = []
    for line, fields in rows:
        if len(fields) != width:
            ragged_rows.append({"line": line, "expected": width, "actual": len(fields)})

    # Duplicate header names.
    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header, start=1):
        positions.setdefault(name, []).append(index)
    duplicate_headers = [
        {"name": name, "columns": cols, "line": header_line}
        for name, cols in positions.items()
        if len(cols) > 1
    ]

    columns: list[dict[str, Any]] = []
    type_drift: list[dict[str, Any]] = []
    row_count = len(rows)
    for col_index, name in enumerate(header):
        cells: list[tuple[int, str, str, Any]] = []  # line, raw, type, parsed
        nulls = 0
        for line, fields in rows:
            if col_index >= len(fields):
                nulls += 1  # missing cell in a ragged row
                continue
            raw = fields[col_index].strip()
            if raw == "":
                nulls += 1
                continue
            kind, parsed = _classify(raw)
            cells.append((line, raw, kind, parsed))

        counts: Counter[str] = Counter(kind for _, _, kind, _ in cells)
        resolved = _resolve_type(counts) or STRING
        drift_lines: list[int] = []
        conforming: list[tuple[str, Any]] = []
        for line, raw, kind, parsed in cells:
            if kind == resolved or (kind == INT and resolved == FLOAT):
                if resolved == FLOAT:
                    conforming.append((kind, float(parsed)))
                else:
                    conforming.append((kind, parsed))
            else:
                drift_lines.append(line)
                type_drift.append(
                    {
                        "line": line,
                        "column": name,
                        "value": raw,
                        "expected_type": resolved,
                        "actual_type": kind,
                    }
                )

        minimum: Any = None
        maximum: Any = None
        if resolved != BOOL and conforming:
            values = [value for _, value in conforming]
            minimum, maximum = min(values), max(values)

        non_null = len(cells)
        null_rate = nulls / row_count if row_count else 0.0
        columns.append(
            {
                "index": col_index + 1,
                "name": name,
                "type": resolved,
                "rows": row_count,
                "non_null": non_null,
                "nulls": nulls,
                "null_rate": round(null_rate, 6),
                "distinct": len({raw for _, raw, _, _ in cells}),
                "min": minimum,
                "max": maximum,
                "drift_lines": drift_lines,
            }
        )

    high_null_columns = [
        {"name": col["name"], "index": col["index"], "null_rate": col["null_rate"]}
        for col in columns
        if row_count and col["null_rate"] >= high_null_threshold
    ]

    return {
        "dialect": dialect,
        "header_line": header_line,
        "header": header,
        "row_count": row_count,
        "column_count": width,
        "columns": columns,
        "ragged_rows": ragged_rows,
        "duplicate_headers": duplicate_headers,
        "high_null_columns": high_null_columns,
        "type_drift": type_drift,
    }


__all__ = ["profile_csv", "TYPE_ORDER"]
