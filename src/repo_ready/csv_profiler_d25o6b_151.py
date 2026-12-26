"""Profile CSV text: dialect, per-column statistics and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard :mod:`csv` module only and
returns a JSON-serializable report.  Columns are listed in header order.

Per column the report gives:

* ``type``: ``int``, ``float``, ``bool``, ``iso_date`` or ``string``.  A column
  is typed by the narrowest kind that fits every non-null cell (``int`` values
  also fit ``float``).  Columns with no non-null cells are ``string``.
* ``null_count`` / ``null_rate``: empty (after stripping whitespace) cells.  A
  cell missing from a ragged short row counts as null; extra cells of a long
  row are ignored.
* ``distinct_count``: distinct non-null stripped values.
* ``min`` / ``max``: bounds of the non-null values (``None`` when there are
  none).  ISO dates compare lexically, which matches chronological order.

Anomalies:

* ``duplicate_headers``: header names used more than once.
* ``ragged_rows``: data records whose field count differs from the header.
* ``type_drift``: in a column that mixes kinds, cells whose kind differs from
  the most common non-string kind of that column.
* ``high_null_columns``: columns whose null rate is above the threshold.

Every line number is the 1-based physical line on which the record starts.
Blank lines are skipped and are not counted as rows.  The delimiter is taken
from the caller or inferred deterministically from the candidates in
:data:`DEFAULT_DELIMITERS`.
"""

from __future__ import annotations

import csv
import datetime as _dt
import io
import math
import re
from collections import Counter
from typing import Any, Iterator

__all__ = ["DEFAULT_DELIMITERS", "DEFAULT_HIGH_NULL_THRESHOLD", "profile_csv"]

DEFAULT_DELIMITERS = (",", ";", "\t", "|")
DEFAULT_HIGH_NULL_THRESHOLD = 0.5

_INT_RE = re.compile(r"[+-]?[0-9]+\Z")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\Z")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}\Z")
_BOOL_VALUES = {"true": True, "false": False}
_KIND_ORDER = ("int", "float", "bool", "iso_date", "string")


def _records(text: str, delimiter: str) -> Iterator[tuple[int, list[str]]]:
    """Yield ``(start_line, fields)`` for every non-blank CSV record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    start = 1
    try:
        for row in reader:
            end = reader.line_num
            if row:
                yield start, row
            start = end + 1
    except csv.Error as exc:
        raise ValueError(f"malformed CSV at line {start}: {exc}") from exc


def _sniff_delimiter(text: str) -> str:
    """Pick the candidate delimiter giving the most consistent row widths."""
    best = DEFAULT_DELIMITERS[0]
    best_score: tuple[bool, int, int] | None = None
    for candidate in DEFAULT_DELIMITERS:
        try:
            widths = [len(row) for _, row in _records(text, candidate)]
        except ValueError:
            continue
        if not widths:
            continue
        width = widths[0]
        score = (width > 1, sum(1 for w in widths if w == width), width)
        if best_score is None or score > best_score:
            best, best_score = candidate, score
    return best


def _classify(value: str) -> tuple[str, Any]:
    """Return ``(kind, parsed_value)`` for one non-empty stripped cell."""
    if _INT_RE.match(value):
        return "int", int(value)
    if _FLOAT_RE.match(value):
        number = float(value)
        if math.isfinite(number):
            return "float", number
        return "string", value
    lowered = value.lower()
    if lowered in _BOOL_VALUES:
        return "bool", _BOOL_VALUES[lowered]
    if _DATE_RE.match(value):
        try:
            _dt.date.fromisoformat(value)
        except ValueError:
            return "string", value
        return "iso_date", value
    return "string", value


def _column_type(kinds: set[str]) -> str:
    if not kinds:
        return "string"
    for name, allowed in (
        ("int", {"int"}),
        ("float", {"int", "float"}),
        ("bool", {"bool"}),
        ("iso_date", {"iso_date"}),
    ):
        if kinds <= allowed:
            return name
    return "string"


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report.

    The first non-blank record is the header.  ``delimiter`` must be a single
    character; when ``None`` it is inferred.  ``high_null_threshold`` is a
    fraction in ``[0, 1]``; columns with a null rate strictly above it are
    reported as high-null.

    Raises ``TypeError`` if ``text`` is not a string, ``ValueError`` for an
    invalid delimiter or threshold, or for malformed CSV that the parser rejects.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    elif not isinstance(delimiter, str) or len(delimiter) != 1:
        raise ValueError("delimiter must be a single character")
    if (
        isinstance(high_null_threshold, bool)
        or not isinstance(high_null_threshold, (int, float))
        or not 0 <= high_null_threshold <= 1
    ):
        raise ValueError("high_null_threshold must be a number between 0 and 1")

    rows = list(_records(text, delimiter))
    header_line: int | None = None
    header: list[str] = []
    data: list[tuple[int, list[str]]] = []
    if rows:
        header_line, header = rows[0]
        data = rows[1:]
    width = len(header)
    row_count = len(data)

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header, start=1):
        positions.setdefault(name, []).append(index)
    duplicate_headers = [
        {"name": name, "line": header_line, "columns": cols}
        for name, cols in positions.items()
        if len(cols) > 1
    ]

    ragged_rows = [
        {"line": line, "expected": width, "actual": len(row)}
        for line, row in data
        if len(row) != width
    ]

    columns: list[dict[str, Any]] = []
    type_drift: list[dict[str, Any]] = []
    high_null_columns: list[dict[str, Any]] = []
    for index, name in enumerate(header):
        nulls = 0
        cells: list[tuple[int, str, Any, str]] = []
        for line, row in data:
            raw = row[index].strip() if index < len(row) else ""
            if raw == "":
                nulls += 1
                continue
            kind, parsed = _classify(raw)
            cells.append((line, kind, parsed, raw))

        column_type = _column_type({cell[1] for cell in cells})
        if column_type == "string" and cells:
            counts = Counter(cell[1] for cell in cells)
            dominant = max((k for k in _KIND_ORDER if counts[k]), key=lambda k: counts[k])
            if dominant != "string":
                for line, kind, _, raw in cells:
                    if kind != dominant:
                        type_drift.append(
                            {
                                "column": name,
                                "column_index": index + 1,
                                "line": line,
                                "expected": dominant,
                                "actual": kind,
                                "value": raw,
                            }
                        )

        if column_type == "string":
            values: list[Any] = [cell[3] for cell in cells]
        elif column_type == "float":
            values = [float(cell[2]) for cell in cells]
        else:
            values = [cell[2] for cell in cells]
        null_rate = round(nulls / row_count, 6) if row_count else 0.0
        entry = {
            "index": index + 1,
            "name": name,
            "type": column_type,
            "null_count": nulls,
            "null_rate": null_rate,
            "distinct_count": len({cell[3] for cell in cells}),
            "min": min(values) if values else None,
            "max": max(values) if values else None,
        }
        columns.append(entry)
        if row_count and null_rate > high_null_threshold:
            high_null_columns.append(
                {"index": index + 1, "name": name, "null_rate": null_rate}
            )

    return {
        "delimiter": delimiter,
        "header_line": header_line,
        "row_count": row_count,
        "column_count": width,
        "columns": columns,
        "duplicate_headers": duplicate_headers,
        "ragged_rows": ragged_rows,
        "type_drift": type_drift,
        "high_null_columns": high_null_columns,
    }
