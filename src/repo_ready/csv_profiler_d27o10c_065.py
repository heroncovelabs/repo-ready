"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

The profiler reads CSV *text* with the standard library :mod:`csv` module only
and returns a JSON-serializable report.  Nothing is written to disk and the
output depends only on the input text and the keyword arguments.

Dialect
-------
The field delimiter is taken from ``delimiter`` when given.  Otherwise
:class:`csv.Sniffer` chooses among ``,``, ``;``, tab and ``|``; if it cannot
decide, ``,`` is used.  The quote character is ``"`` and doubled quotes are
escaped as usual.

Cell types
----------
Each non-blank cell (after stripping surrounding whitespace) is classified as:

``bool``      ``true`` or ``false`` (case-insensitive)
``int``       optional sign followed by decimal digits
``float``     decimal number with optional fraction and exponent (no ``nan``/``inf``)
``iso_date``  ``YYYY-MM-DD`` that :meth:`datetime.date.fromisoformat` accepts
``string``    anything else

A column's type is the most common type among its non-null cells.  When the
column holds at least one ``float``, its ``int`` cells count as ``float``.
Ties are broken by the type that appears first in the column.  Every other
non-null cell is *type drift* and is reported with its 1-based line number,
regardless of how short the column is.

Rows and lines
--------------
Blank lines are ignored.  The first remaining record is the header.  Every
other record is a data row whose line number is the 1-based physical line on
which the record starts.  A row shorter than the header is *ragged*: its
missing cells count as null.  A row longer than the header is also *ragged*;
its extra cells are not profiled.  Null rates use the number of data rows as
denominator.

Report
------
``delimiter``, ``header``, ``row_count``, ``columns`` (one entry per header
column, in header order) and the issue lists ``ragged_rows``,
``duplicate_headers``, ``high_null_columns`` and ``type_drift``.  Every list
is sorted by line and then column index, so the report is reproducible.
"""

from __future__ import annotations

import csv
import io
import math
import re
from datetime import date
from typing import Any

__all__ = ["profile_csv", "CELL_TYPES", "DEFAULT_HIGH_NULL_THRESHOLD"]

CELL_TYPES = ("bool", "int", "float", "iso_date", "string")
DEFAULT_HIGH_NULL_THRESHOLD = 0.5

_SNIFF_DELIMITERS = ",;\t|"
_INT_RE = re.compile(r"[+-]?[0-9]+")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


def _classify(value: str) -> str:
    """Return the type of a stripped, non-empty cell."""
    lowered = value.lower()
    if lowered in ("true", "false"):
        return "bool"
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value):
        return "float"
    if _DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _sniff_delimiter(text: str) -> str:
    sample = text[:8192]
    try:
        return csv.Sniffer().sniff(sample, delimiters=_SNIFF_DELIMITERS).delimiter
    except csv.Error:
        return ","


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, cells)`` for every non-blank CSV record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records: list[tuple[int, list[str]]] = []
    previous_end = 0
    try:
        for cells in reader:
            start = previous_end + 1
            previous_end = reader.line_num
            if cells:
                records.append((start, cells))
    except csv.Error as exc:
        raise ValueError(f"malformed CSV at line {reader.line_num + 1}: {exc}") from exc
    return records


def _column_profile(
    index: int,
    name: str,
    cells: list[tuple[int, str | None]],
    row_count: int,
    high_null_threshold: float,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any] | None]:
    """Profile one column.

    ``cells`` holds ``(line, value)`` per data row; ``value`` is ``None`` when the
    row is short and has no cell for this column.
    Returns ``(column_entry, drift_issues, high_null_issue_or_None)``.
    """
    stripped: list[tuple[int, str | None, str | None]] = []  # line, value, type
    null_count = 0
    for line, raw in cells:
        value = None if raw is None else raw.strip()
        if value:
            stripped.append((line, value, _classify(value)))
        else:
            null_count += 1

    # Effective type: int counts as float once the column holds a float.
    has_float = any(kind == "float" for _, _, kind in stripped)
    effective: list[tuple[int, str, str]] = []
    for line, value, kind in stripped:
        eff = "float" if (has_float and kind == "int") else kind
        effective.append((line, value, eff))

    counts: dict[str, int] = {}
    first_seen: dict[str, int] = {}
    for position, (_, _, eff) in enumerate(effective):
        counts[eff] = counts.get(eff, 0) + 1
        first_seen.setdefault(eff, position)

    if counts:
        dominant = min(counts, key=lambda t: (-counts[t], first_seen[t]))
    else:
        dominant = "string"

    drift = [
        {"line": line, "column": index, "name": name, "value": value, "expected_type": dominant}
        for line, value, eff in effective
        if eff != dominant
    ]

    conforming = [value for _, value, eff in effective if eff == dominant]
    minimum: Any = None
    maximum: Any = None
    if dominant in ("int", "float"):
        numbers = [float(v) if dominant == "float" else int(v) for v in conforming]
        if numbers:
            minimum, maximum = min(numbers), max(numbers)
    elif dominant in ("iso_date", "string"):
        if conforming:
            minimum, maximum = min(conforming), max(conforming)

    null_rate = round(null_count / row_count, 6) if row_count else 0.0
    entry = {
        "index": index,
        "name": name,
        "type": dominant,
        "null_count": null_count,
        "null_rate": null_rate,
        "distinct_count": len({value for _, value, _ in stripped}),
        "min": minimum,
        "max": maximum,
        "drift_count": len(drift),
    }
    high_null = None
    if row_count and null_rate > high_null_threshold:
        high_null = {
            "index": index,
            "name": name,
            "null_count": null_count,
            "null_rate": null_rate,
            "threshold": high_null_threshold,
        }
    return entry, drift, high_null


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report.

    ``high_null_threshold`` is the null rate above which a column is reported
    as high-null.  Empty or blank input yields an empty report with no columns.
    """
    if not isinstance(text, str):
        raise TypeError("text must be str")
    if delimiter is not None and (not isinstance(delimiter, str) or len(delimiter) != 1):
        raise ValueError("delimiter must be a single character")
    if isinstance(high_null_threshold, bool) or not isinstance(high_null_threshold, (int, float)):
        raise TypeError("high_null_threshold must be a number")
    if not math.isfinite(high_null_threshold) or not 0 <= high_null_threshold <= 1:
        raise ValueError("high_null_threshold must be within [0, 1]")

    if delimiter is None:
        delimiter = _sniff_delimiter(text)

    records = _read_records(text, delimiter)
    if not records:
        return {
            "delimiter": delimiter,
            "header": [],
            "header_line": None,
            "row_count": 0,
            "columns": [],
            "ragged_rows": [],
            "duplicate_headers": [],
            "high_null_columns": [],
            "type_drift": [],
        }

    header_line, header = records[0]
    rows = records[1:]
    width = len(header)

    ragged_rows = [
        {"line": line, "expected": width, "actual": len(cells)}
        for line, cells in rows
        if len(cells) != width
    ]
    ragged_rows.sort(key=lambda r: r["line"])

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header):
        positions.setdefault(name, []).append(index)
    duplicate_headers = [
        {"name": name, "columns": idxs, "line": header_line}
        for name, idxs in sorted(positions.items(), key=lambda kv: kv[1][0])
        if len(idxs) > 1
    ]

    columns: list[dict[str, Any]] = []
    type_drift: list[dict[str, Any]] = []
    high_null_columns: list[dict[str, Any]] = []
    for index, name in enumerate(header):
        cells = [
            (line, cells_[index] if index < len(cells_) else None)
            for line, cells_ in rows
        ]
        entry, drift, high_null = _column_profile(
            index, name, cells, len(rows), high_null_threshold
        )
        columns.append(entry)
        type_drift.extend(drift)
        if high_null is not None:
            high_null_columns.append(high_null)

    type_drift.sort(key=lambda d: (d["line"], d["column"]))
    return {
        "delimiter": delimiter,
        "header": list(header),
        "header_line": header_line,
        "row_count": len(rows),
        "columns": columns,
        "ragged_rows": ragged_rows,
        "duplicate_headers": duplicate_headers,
        "high_null_columns": high_null_columns,
        "type_drift": type_drift,
    }
