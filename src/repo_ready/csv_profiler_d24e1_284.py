"""Profile CSV text: per-column types, null rates and data-quality anomalies.

The profiler reads CSV text with the stdlib :mod:`csv` module only.  The first
non-blank record is the header; every later non-blank record is a data row.

Per column the report contains ``type`` (``int``, ``float``, ``bool``,
``iso_date`` or ``string``), ``null_count``, ``null_rate``, ``distinct_count``
and ``min``/``max`` bounds.  Empty cells are nulls.  A column whose non-null
values mix kinds is typed ``string``.

Anomalies (each has ``kind`` and ``line``, the 1-based physical line on which
the record starts, or ``None`` for column-level findings):

* ``ragged_row``: a data row whose field count differs from the header.  Short
  rows are padded with empty cells and long rows are truncated for statistics.
* ``duplicate_header``: a header name that repeats an earlier header name.
* ``high_null``: a column whose null rate is greater than the threshold.
* ``type_drift``: a value whose kind differs from the column's dominant kind.

Results are deterministic: columns follow header order and anomalies are sorted
by line, kind and column.
"""

from __future__ import annotations

import csv
import io
import re
from collections import Counter
from datetime import date
from typing import Any

__all__ = ["profile_csv"]

_INT_RE = re.compile(r"[+-]?[0-9]+")
_FLOAT_RE = re.compile(r"[+-]?([0-9]+\.?[0-9]*|\.[0-9]+)([eE][+-]?[0-9]+)?")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_BOOL_WORDS = ("true", "false")
_FAMILY_ORDER = ("number", "bool", "iso_date", "string")  # tie-break order
_SNIFF_DELIMITERS = ",;\t|"


def _cell_kind(cell: str) -> str | None:
    """Return the kind of a stripped cell, or ``None`` for an empty cell."""
    value = cell.strip()
    if not value:
        return None
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value):
        return "float"
    if value.lower() in _BOOL_WORDS:
        return "bool"
    if _DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _family(kind: str) -> str:
    return "number" if kind in ("int", "float") else kind


def _column_type(kinds: set[str]) -> str:
    """Return the reported type for the set of non-null kinds in a column."""
    if not kinds:
        return "string"
    if kinds <= {"int", "float"}:
        return "float" if "float" in kinds else "int"
    if len(kinds) == 1:
        return next(iter(kinds))
    return "string"


def _sniff_delimiter(text: str) -> str:
    try:
        return csv.Sniffer().sniff(text[:4096], delimiters=_SNIFF_DELIMITERS).delimiter
    except csv.Error:
        return ","


def _profile_column(
    index: int,
    name: str,
    entries: list[tuple[int, str, str | None]],
    row_count: int,
    high_null_threshold: float,
    anomalies: list[dict[str, Any]],
) -> dict[str, Any]:
    values = [(line, raw, kind) for line, raw, kind in entries if kind is not None]
    null_count = row_count - len(values)
    null_rate = round(null_count / row_count, 6) if row_count else 0.0
    kinds = {kind for _, _, kind in values if kind is not None}
    column_type = _column_type(kinds)
    distinct_count = len({raw for _, raw, _ in values})

    lo: Any = None
    hi: Any = None
    if values:
        counts = Counter(_family(kind) for _, _, kind in values)
        dominant = max(
            (family for family in _FAMILY_ORDER if counts[family]),
            key=lambda family: (counts[family], -_FAMILY_ORDER.index(family)),
        )
        if dominant != "string":
            expected = _column_type({kind for _, _, kind in values if _family(kind) == dominant})
            for line, raw, kind in values:
                if _family(kind) != dominant:
                    anomalies.append(
                        {
                            "kind": "type_drift",
                            "line": line,
                            "column": name,
                            "expected": expected,
                            "value": raw,
                        }
                    )
        members = [(raw, kind) for _, raw, kind in values if _family(kind) == dominant]
        if dominant == "number":
            numbers = [int(raw) if kind == "int" else float(raw) for raw, kind in members]
            if column_type == "float":
                numbers = [float(number) for number in numbers]
            lo, hi = min(numbers), max(numbers)
        elif dominant in ("iso_date", "string"):
            raws = [raw for raw, _ in members]
            lo, hi = min(raws), max(raws)

    if row_count and null_rate > high_null_threshold:
        anomalies.append(
            {"kind": "high_null", "line": None, "column": name, "null_rate": null_rate}
        )

    return {
        "index": index,
        "name": name,
        "type": column_type,
        "null_count": null_count,
        "null_rate": null_rate,
        "distinct_count": distinct_count,
        "min": lo,
        "max": hi,
    }


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = 0.5,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a JSON-serializable report.

    ``delimiter`` is a single character; ``None`` sniffs it from the text and
    falls back to ``","``.  ``high_null_threshold`` must be within ``[0, 1]``.

    Raises :class:`TypeError` if ``text`` is not a string and
    :class:`ValueError` if ``delimiter`` or ``high_null_threshold`` is invalid.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if (
        isinstance(high_null_threshold, bool)
        or not isinstance(high_null_threshold, (int, float))
        or not 0 <= high_null_threshold <= 1
    ):
        raise ValueError("high_null_threshold must be a number between 0 and 1")
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    elif not isinstance(delimiter, str) or len(delimiter) != 1:
        raise ValueError("delimiter must be a single character")

    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    header: list[str] | None = None
    header_line = 0
    records: list[tuple[int, list[str]]] = []
    while True:
        start = reader.line_num + 1
        try:
            row = next(reader)
        except StopIteration:
            break
        if not row:
            continue
        if header is None:
            header, header_line = row, start
        else:
            records.append((start, row))

    dialect = {"delimiter": delimiter}
    if header is None:
        return {"dialect": dialect, "row_count": 0, "columns": [], "anomalies": []}

    anomalies: list[dict[str, Any]] = []
    seen: set[str] = set()
    for name in header:
        if name in seen:
            anomalies.append(
                {"kind": "duplicate_header", "line": header_line, "column": name}
            )
        seen.add(name)

    width = len(header)
    cells: list[list[tuple[int, str, str | None]]] = [[] for _ in header]
    for line, row in records:
        if len(row) != width:
            anomalies.append(
                {
                    "kind": "ragged_row",
                    "line": line,
                    "expected": width,
                    "actual": len(row),
                }
            )
        padded = (row + [""] * width)[:width]
        for index, cell in enumerate(padded):
            cells[index].append((line, cell.strip(), _cell_kind(cell)))

    row_count = len(records)
    columns = [
        _profile_column(index, name, cells[index], row_count, high_null_threshold, anomalies)
        for index, name in enumerate(header)
    ]
    anomalies.sort(key=lambda a: (a["line"] or 0, a["kind"], str(a.get("column", ""))))
    return {
        "dialect": dialect,
        "row_count": row_count,
        "columns": columns,
        "anomalies": anomalies,
    }
