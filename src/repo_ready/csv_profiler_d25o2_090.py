"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

Pure standard library (:mod:`csv`, :mod:`datetime`, :mod:`re`).  The entry
point :func:`profile_csv` takes CSV text and returns a JSON-serializable
dict with:

- ``dialect``: the delimiter and quote character used, and the row count;
- ``columns``: one entry per header column, in header order, with the
  inferred ``type`` (``int``, ``float``, ``bool``, ``iso_date`` or
  ``string``), ``count``, ``nulls``, ``null_rate``, ``distinct`` and
  ``min``/``max`` bounds of the non-null values;
- ``anomalies``: ``ragged_rows``, ``duplicate_headers``,
  ``high_null_columns`` and ``type_drift`` findings.  Every row-level
  finding carries the exact 1-based physical line number of the row.

Type rules: a column is ``int`` when all non-null values are integers,
``float`` when they are numbers and at least one is not an integer,
``bool`` when all are ``true``/``false`` (case-insensitive), ``iso_date``
when all are strict ``YYYY-MM-DD`` calendar dates, and ``string``
otherwise.  Empty cells, and cells equal to a configured null marker, are
nulls and are excluded from types, bounds and distinct counts.

Type drift: among the non-null values of a column the most common kind
is the dominant kind (ties go to the kind seen first).  A value of another
kind is drift, except that ints and floats are compatible with each other.

Ragged rows are rows whose cell count differs from the header.  Missing
cells count as nulls; surplus cells are ignored by the profile.  Blank
lines are skipped.
"""

from __future__ import annotations

import csv
import io
import re
from collections.abc import Iterable
from datetime import date
from typing import Any

__all__ = ["DEFAULT_NULL_VALUES", "profile_csv"]

#: Cell values (after stripping) that count as nulls by default.
DEFAULT_NULL_VALUES = frozenset({"", "null", "NULL", "NA", "N/A", "none", "None"})

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")

def _kind(value: str) -> str:
    """Return the kind of one non-null, stripped cell value."""
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value):
        return "float"
    if value.lower() in ("true", "false"):
        return "bool"
    if _DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _column_type(kinds: set[str]) -> str:
    """Return the most specific column type that holds every kind in ``kinds``."""
    if not kinds:
        return "string"
    if kinds == {"int"}:
        return "int"
    if kinds <= {"int", "float"}:
        return "float"
    if kinds == {"bool"}:
        return "bool"
    if kinds == {"iso_date"}:
        return "iso_date"
    return "string"


def _compatible(kind: str, dominant: str) -> bool:
    if kind == dominant:
        return True
    return kind in ("int", "float") and dominant in ("int", "float")


def _bounds(values: list[str], column_type: str) -> tuple[Any, Any]:
    """Return ``(min, max)`` of the non-null values for the column type."""
    if not values or column_type == "bool":
        return None, None
    if column_type in ("int", "float"):
        numbers = [int(v) if column_type == "int" else float(v) for v in values]
        return min(numbers), max(numbers)
    # iso_date and string bounds compare the text; ISO dates sort correctly.
    return min(values), max(values)


def _dominant_kind(kind_counts: dict[str, int]) -> str | None:
    """Return the most common kind, ties resolved by first appearance."""
    best: str | None = None
    for kind, count in kind_counts.items():
        if best is None or count > kind_counts[best]:
            best = kind
    return best


def _sniff_dialect(text: str) -> dict[str, str]:
    """Return the delimiter and quote character, defaulting to ``,`` and ``"``."""
    sample = "\n".join(text.splitlines()[:20])
    try:
        sniffed = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        delimiter = sniffed.delimiter
        quotechar = sniffed.quotechar or '"'
    except csv.Error:
        delimiter, quotechar = ",", '"'
    return {"delimiter": delimiter, "quotechar": quotechar}


def _validate(
    text: object, null_values: Iterable[str], high_null_threshold: object
) -> frozenset[str]:
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")
    if isinstance(high_null_threshold, bool) or not isinstance(
        high_null_threshold, (int, float)
    ):
        raise TypeError("high_null_threshold must be a number")
    if not 0.0 <= high_null_threshold <= 1.0:
        raise ValueError("high_null_threshold must be between 0 and 1")
    nulls = frozenset(null_values)
    if not all(isinstance(n, str) for n in nulls):
        raise TypeError("null_values must contain only strings")
    return nulls


def profile_csv(
    text: str,
    *,
    null_values: Iterable[str] = DEFAULT_NULL_VALUES,
    high_null_threshold: float = 0.5,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report.

    The first non-blank row is the header.  A column is reported as
    ``high_null`` when its null rate is at least ``high_null_threshold``.
    Raises :class:`TypeError` for a non-string ``text`` or a bad threshold
    type, and :class:`ValueError` for a threshold outside ``[0, 1]``.
    """
    nulls = _validate(text, null_values, high_null_threshold)
    dialect = _sniff_dialect(text)
    reader = csv.reader(
        io.StringIO(text),
        delimiter=dialect["delimiter"],
        quotechar=dialect["quotechar"],
    )

    header: list[str] | None = None
    header_line = 0
    rows: list[tuple[int, list[str]]] = []  # (1-based start line, cells)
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
        rows.append((start, record))

    if header is None:
        return {
            "dialect": {**dialect, "row_count": 0},
            "columns": [],
            "anomalies": {
                "ragged_rows": [],
                "duplicate_headers": [],
                "high_null_columns": [],
                "type_drift": [],
            },
        }

    width = len(header)
    anomalies: dict[str, list[dict[str, Any]]] = {
        "ragged_rows": [],
        "duplicate_headers": [],
        "high_null_columns": [],
        "type_drift": [],
    }

    seen: dict[str, int] = {}
    for index, name in enumerate(header):
        if name in seen:
            anomalies["duplicate_headers"].append(
                {"line": header_line, "name": name, "first_index": seen[name], "index": index}
            )
        else:
            seen[name] = index

    row_count = len(rows)
    columns: list[dict[str, Any]] = []
    drift: list[tuple[int, int, dict[str, Any]]] = []
    values_by_col: list[list[str]] = [[] for _ in range(width)]
    kinds_by_col: list[dict[str, int]] = [{} for _ in range(width)]
    kind_rows: list[list[tuple[int, str, str]]] = [[] for _ in range(width)]
    null_counts = [0] * width

    for line, cells in rows:
        if len(cells) != width:
            anomalies["ragged_rows"].append(
                {"line": line, "expected": width, "found": len(cells)}
            )
        for col in range(width):
            raw = cells[col].strip() if col < len(cells) else ""
            if raw in nulls:
                null_counts[col] += 1
                continue
            kind = _kind(raw)
            values_by_col[col].append(raw)
            kinds_by_col[col][kind] = kinds_by_col[col].get(kind, 0) + 1
            kind_rows[col].append((line, raw, kind))

    for col in range(width):
        kinds = set(kinds_by_col[col])
        column_type = _column_type(kinds)
        values = values_by_col[col]
        low, high = _bounds(values, column_type)
        null_rate = round(null_counts[col] / row_count, 6) if row_count else 0.0
        name = header[col]
        columns.append(
            {
                "index": col,
                "name": name,
                "type": column_type,
                "count": row_count,
                "nulls": null_counts[col],
                "null_rate": null_rate,
                "distinct": len(set(values)),
                "min": low,
                "max": high,
            }
        )
        if row_count and null_rate >= high_null_threshold:
            anomalies["high_null_columns"].append(
                {"name": name, "index": col, "null_rate": null_rate}
            )
        dominant = _dominant_kind(kinds_by_col[col])
        if dominant is None:
            continue
        for line, raw, kind in kind_rows[col]:
            if not _compatible(kind, dominant):
                drift.append(
                    (
                        line,
                        col,
                        {
                            "line": line,
                            "column": name,
                            "value": raw,
                            "expected": dominant,
                            "found": kind,
                        },
                    )
                )

    drift.sort(key=lambda item: (item[0], item[1]))
    anomalies["type_drift"] = [item[2] for item in drift]
    return {
        "dialect": {**dialect, "row_count": row_count},
        "columns": columns,
        "anomalies": anomalies,
    }
