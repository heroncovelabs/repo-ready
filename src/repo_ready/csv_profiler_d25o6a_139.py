"""Deterministic CSV schema profiler and data-quality anomaly detector.

``profile_csv`` takes CSV text and returns a JSON-serializable report built
only from the stdlib ``csv`` module.  For every column (in header order) it
reports the inferred type, null count and rate, distinct non-null count and
min/max bounds.  It also reports ragged rows, duplicate header names,
high-null columns and type-drift cells, with 1-based physical line numbers.

Type inference
    Each non-null cell (after stripping surrounding whitespace) is classified
    as ``int``, ``float``, ``bool`` (``true``/``false``, case-insensitive),
    ``iso_date`` (strict ``YYYY-MM-DD`` that is a valid calendar date) or
    ``string``.  The column type is the most common kind among its non-null
    cells.  Ties are broken by the fixed order int, float, bool, iso_date,
    string.  Once a column holds any float cell, int cells count as float.
    Every other non-null cell is type drift and is reported with its line.

Ragged rows (field count differs from the header) are reported and excluded
from column statistics.  Blank lines are ignored.  Malformed input is reported
as data, not raised, except for a non-string ``text`` or an invalid
``delimiter``/``null_threshold``.
"""

from __future__ import annotations

import csv
import datetime as _dt
import io
import re
from collections import Counter
from typing import Any

TYPE_ORDER = ("int", "float", "bool", "iso_date", "string")
DEFAULT_NULL_THRESHOLD = 0.5

_INT_RE = re.compile(r"[+-]?\d+\Z")
_FLOAT_RE = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?\Z")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}\Z")


def _classify(value: str) -> str:
    """Return the kind of a non-null, stripped cell value."""
    if _INT_RE.match(value):
        return "int"
    if _FLOAT_RE.match(value):
        return "float"
    if value.lower() in ("true", "false"):
        return "bool"
    if _DATE_RE.match(value):
        try:
            _dt.date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _dominant_type(kinds: Counter) -> str | None:
    """Pick the column type from per-kind counts of non-null cells."""
    counts = Counter(kinds)
    if counts.get("float"):
        counts["float"] += counts.pop("int", 0)
    if not counts:
        return None
    best = max(counts.values())
    for kind in TYPE_ORDER:
        if counts.get(kind) == best:
            return kind
    return None  # pragma: no cover - all counts are for known kinds


def _bounds(kind: str, values: list[str]) -> tuple[Any, Any]:
    if not values or kind == "bool":
        return None, None
    if kind in ("int", "float"):
        numbers = [int(v) if kind == "int" else float(v) for v in values]
        return min(numbers), max(numbers)
    # ISO dates and strings: lexical order matches chronological order for
    # zero-padded YYYY-MM-DD.
    return min(values), max(values)


def profile_csv(
    text: str,
    *,
    delimiter: str = ",",
    null_threshold: float = DEFAULT_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic report dict.

    The first non-blank record is the header.  Empty input yields no columns
    and zero rows.  ``null_threshold`` (0..1 inclusive) is the null rate at or
    above which a column is listed as high-null.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if not isinstance(delimiter, str) or len(delimiter) != 1:
        raise ValueError("delimiter must be a single character")
    if isinstance(null_threshold, bool) or not isinstance(null_threshold, (int, float)):
        raise TypeError("null_threshold must be a number")
    if not 0.0 <= null_threshold <= 1.0:
        raise ValueError("null_threshold must be between 0 and 1")

    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    header: list[str] | None = None
    header_line = 0
    rows: list[tuple[int, list[str]]] = []  # (1-based start line, fields)
    ragged: list[dict[str, Any]] = []

    while True:
        start = reader.line_num + 1
        try:
            fields = next(reader)
        except StopIteration:
            break
        if not fields:
            continue  # blank line
        if header is None:
            header = [name.strip() for name in fields]
            header_line = start
            continue
        if len(fields) != len(header):
            ragged.append(
                {"line": start, "expected_fields": len(header), "actual_fields": len(fields)}
            )
            continue
        rows.append((start, fields))

    header = header or []
    ncols = len(header)

    name_positions: dict[str, list[int]] = {}
    for idx, name in enumerate(header, start=1):
        name_positions.setdefault(name, []).append(idx)
    duplicate_headers = [
        {"name": name, "columns": positions}
        for name, positions in sorted(name_positions.items())
        if len(positions) > 1
    ]

    well_formed = len(rows)
    columns: list[dict[str, Any]] = []
    drift: list[tuple[int, int, dict[str, Any]]] = []
    # Per column: list of (line, value, kind) for non-null cells.
    cells_by_col: list[list[tuple[int, str, str]]] = [[] for _ in range(ncols)]
    null_counts = [0] * ncols

    for line, fields in rows:
        for col, raw in enumerate(fields):
            value = raw.strip()
            if value == "":
                null_counts[col] += 1
            else:
                cells_by_col[col].append((line, value, _classify(value)))

    for col in range(ncols):
        cells = cells_by_col[col]
        kinds = Counter(kind for _, _, kind in cells)
        dominant = _dominant_type(kinds)
        if dominant is None:
            col_type = "string"
        else:
            col_type = dominant
        # Cells that count toward the dominant type after the int/float merge.
        matches = {"int", "float"} if col_type == "float" else {col_type}
        kept_values = []
        for line, value, kind in cells:
            if kind in matches:
                kept_values.append(value)
            else:
                drift.append(
                    (
                        line,
                        col,
                        {
                            "line": line,
                            "column": header[col],
                            "value": value,
                            "expected_type": col_type,
                            "actual_type": kind,
                        },
                    )
                )
        if dominant is None:
            kept_values = []
        distinct = len({value for _, value, _ in cells})
        low, high = _bounds(col_type, kept_values)
        null_rate = null_counts[col] / well_formed if well_formed else 0.0
        columns.append(
            {
                "index": col + 1,
                "name": header[col],
                "type": col_type,
                "null_count": null_counts[col],
                "null_rate": null_rate,
                "distinct_count": distinct,
                "min": low,
                "max": high,
            }
        )

    drift.sort(key=lambda item: (item[0], item[1]))
    drift_report = [entry for _, _, entry in drift]
    high_null = [c["name"] for c in columns if well_formed and c["null_rate"] >= null_threshold]

    return {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header": header,
        "header_line": header_line or None,
        "row_count": well_formed + len(ragged),
        "well_formed_row_count": well_formed,
        "columns": columns,
        "issues": {
            "ragged_rows": ragged,
            "duplicate_headers": duplicate_headers,
            "high_null_columns": {"threshold": float(null_threshold), "columns": high_null},
            "type_drift": drift_report,
        },
    }
