"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

``profile_csv`` reads CSV text with the standard :mod:`csv` module only and
returns a plain :class:`dict` (JSON-serializable) describing:

- the dialect (delimiter, chosen by :class:`csv.Sniffer` among ``,;|<tab>``
  unless given explicitly, falling back to ``,``);
- per-column inferred type, null count/rate, distinct count and min/max
  bounds, columns reported in header order;
- anomalies: ragged rows, duplicate header names, high-null columns and
  type-drift cells, each with exact 1-based physical line numbers.

Rules
-----

- The first non-blank record is the header. Blank lines (``[]`` records) are
  skipped and never counted as rows.
- Cells are whitespace-stripped. A cell that is empty after stripping is null.
- Non-null cells are classified as ``bool`` (``true``/``false``, any case),
  ``int``, ``float`` (finite decimal or exponent notation), ``iso_date``
  (``YYYY-MM-DD`` that is a real calendar date) or ``string``.
- A column's type is its most common non-null cell type. When the column holds
  at least one ``float`` cell, ``int`` cells count as ``float``. Ties are broken
  by the fixed order ``int, float, bool, iso_date, string``.
- Every other non-null cell is type drift and is reported with its line,
  column and value, even in very short columns.
- Ragged rows (field count differs from the header) are reported and excluded
  from column statistics and row counts.
- Null rates are ``null_count / row_count``; they are ``None`` when there are
  no well-formed data rows. ``min``/``max`` cover conforming cells only.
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

_TYPE_ORDER = ("int", "float", "bool", "iso_date", "string")
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_SNIFF_DELIMITERS = ",;|\t"
_SNIFF_SAMPLE = 8192


def _classify(value: str) -> str:
    """Return the cell type of a stripped, non-empty value."""
    if value.lower() in ("true", "false"):
        return "bool"
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value):
        return "float" if math.isfinite(float(value)) else "string"
    if _DATE_RE.fullmatch(value):
        try:
            _datetime.date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _sniff_delimiter(text: str) -> str:
    try:
        return csv.Sniffer().sniff(text[:_SNIFF_SAMPLE], delimiters=_SNIFF_DELIMITERS).delimiter
    except csv.Error:
        return ","


def _to_bound(type_name: str, value: str) -> Any:
    if type_name == "int":
        return int(value)
    if type_name == "float":
        return float(value)
    return value  # iso_date and string compare correctly as strings


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank CSV record."""
    records: list[tuple[int, list[str]]] = []
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    while True:
        prev_line = reader.line_num
        try:
            row = next(reader)
        except StopIteration:
            break
        if row == []:
            continue
        records.append((prev_line + 1, row))
    return records


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = 0.5,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report.

    ``delimiter`` overrides dialect sniffing. ``high_null_threshold`` is the
    null rate above which a column is reported as high-null (``0 <= t <= 1``).
    """
    if delimiter is not None and (not isinstance(delimiter, str) or len(delimiter) != 1):
        raise ValueError("delimiter must be a single character")
    if not 0 <= high_null_threshold <= 1:
        raise ValueError("high_null_threshold must be between 0 and 1")

    if text.startswith("\ufeff"):
        text = text[1:]
    dialect_delimiter = delimiter if delimiter is not None else _sniff_delimiter(text)
    records = _read_records(text, dialect_delimiter)

    dialect = {"delimiter": dialect_delimiter, "quotechar": '"'}
    if not records:
        return {
            "dialect": dialect,
            "header": [],
            "row_count": 0,
            "columns": [],
            "anomalies": {
                "ragged_rows": [],
                "duplicate_headers": [],
                "high_null_columns": [],
                "type_drift": [],
            },
        }

    header_line, raw_header = records[0]
    names = [name.strip() for name in raw_header]
    width = len(names)

    ragged_rows: list[dict[str, Any]] = []
    rows: list[tuple[int, list[str]]] = []
    for line, fields in records[1:]:
        if len(fields) != width:
            ragged_rows.append({"line": line, "expected": width, "found": len(fields)})
        else:
            rows.append((line, [field.strip() for field in fields]))

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(names, start=1):
        positions.setdefault(name, []).append(index)
    duplicate_headers = [
        {"name": name, "positions": pos, "line": header_line}
        for name, pos in positions.items()
        if len(pos) > 1
    ]

    columns: list[dict[str, Any]] = []
    type_drift: list[dict[str, Any]] = []
    high_null_columns: list[dict[str, Any]] = []
    row_count = len(rows)

    for col, name in enumerate(names):
        cells = [(line, fields[col]) for line, fields in rows]
        non_null = [(line, value) for line, value in cells if value != ""]
        null_count = len(cells) - len(non_null)
        null_rate = null_count / row_count if row_count else None

        typed = [(line, value, _classify(value)) for line, value in non_null]
        type_counts = Counter(t for _, _, t in typed)
        has_float = type_counts["float"] > 0
        merged = Counter(type_counts)
        if has_float:
            merged["float"] += merged.pop("int", 0)

        if merged:
            dominant = max(
                merged,
                key=lambda t: (merged[t], -_TYPE_ORDER.index(t)),
            )
        else:
            dominant = None

        conforming: list[tuple[str, str]] = []
        for line, value, found in typed:
            effective = "float" if (found == "int" and has_float) else found
            if effective == dominant:
                conforming.append((value, dominant))
            else:
                type_drift.append({
                    "line": line,
                    "column": name,
                    "position": col + 1,
                    "value": value,
                    "found_type": found,
                    "expected_type": dominant,
                })

        min_value = max_value = None
        if dominant is not None and dominant != "bool" and conforming:
            bounds = [_to_bound(t, v) for v, t in conforming]
            min_value, max_value = min(bounds), max(bounds)

        if null_rate is not None and null_rate > high_null_threshold:
            high_null_columns.append({
                "column": name,
                "position": col + 1,
                "null_rate": null_rate,
            })

        columns.append({
            "name": name,
            "position": col + 1,
            "type": dominant,
            "type_counts": {t: type_counts[t] for t in _TYPE_ORDER if type_counts[t]},
            "null_count": null_count,
            "null_rate": null_rate,
            "distinct_count": len({value for _, value in non_null}),
            "min": min_value,
            "max": max_value,
        })

    type_drift.sort(key=lambda d: (d["line"], d["position"]))

    return {
        "dialect": dialect,
        "header": names,
        "row_count": row_count,
        "columns": columns,
        "anomalies": {
            "ragged_rows": ragged_rows,
            "duplicate_headers": duplicate_headers,
            "high_null_columns": high_null_columns,
            "type_drift": type_drift,
        },
    }
