"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

:func:`profile_csv` takes CSV *text* and returns a JSON-serializable report:

* ``dialect``: the delimiter and quote character (``csv.Sniffer`` restricted to
  ``, ; <tab> |`` with a comma/double-quote fallback).
* ``header`` and ``row_count`` (data records, blank lines excluded).
* ``columns``: one entry per header position, in column order, with the
  inferred ``type`` (``int``, ``float``, ``bool``, ``iso_date`` or ``string``),
  ``null_count``/``null_rate``, ``distinct_count`` and ``min``/``max`` bounds.
* ``anomalies``: ragged rows, duplicate header names, high-null columns and
  type-drift cells, each carrying a 1-based physical ``line`` number.

Rules:

* A cell is *null* when it is empty after stripping whitespace.  Missing cells
  of short (ragged) rows count as null; extra cells of long rows are ignored
  for column statistics.
* Cell classification order: ``bool`` (``true``/``false``, any case), ``int``,
  ``float`` (finite decimal only), ``iso_date`` (``YYYY-MM-DD`` that is a real
  calendar date), otherwise ``string``.
* Column type is the narrowest type accepting every non-null cell: all ``int``
  is ``int``; ``int``/``float`` mix is ``float``; any other mix is ``string``.
  A column with no non-null cells is ``string``.
* ``dominant_type`` is the most common cell type; ties resolve toward
  ``string``, then ``iso_date``, ``bool``, ``float``, ``int``.
* ``type_drift`` marks a non-null cell whose type differs from the dominant
  type.  An ``int`` cell under a ``float`` dominant is not drift.
* ``min``/``max`` are taken over the cells that match the column type
  (numeric for ``int``/``float``, ISO text for ``iso_date``, text for
  ``string``, which compares every non-null cell as text) and are ``None``
  for ``bool`` or when no values exist.

Only the Python standard library is used; output is deterministic.
"""

from __future__ import annotations

import csv
import io
import math
import re
from collections import Counter, defaultdict
from datetime import date

__all__ = ["DEFAULT_HIGH_NULL_THRESHOLD", "profile_csv"]

DEFAULT_HIGH_NULL_THRESHOLD = 0.5

# Tie-break order for the dominant type (earlier wins on equal counts).
_TIE_ORDER = ("string", "iso_date", "bool", "float", "int")
_ANOMALY_ORDER = {"ragged_row": 0, "duplicate_header": 1, "high_null": 2, "type_drift": 3}

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _classify(value: str) -> str | None:
    """Return the type name of a stripped cell, or ``None`` when it is null."""
    if value == "":
        return None
    if value.lower() in ("true", "false"):
        return "bool"
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value) and math.isfinite(float(value)):
        return "float"
    if _DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _column_type(kinds: set[str]) -> str:
    if not kinds:
        return "string"
    if kinds == {"bool"}:
        return "bool"
    if kinds == {"int"}:
        return "int"
    if kinds <= {"int", "float"}:
        return "float"
    if kinds == {"iso_date"}:
        return "iso_date"
    return "string"


def _dominant(counts: Counter) -> str | None:
    if not counts:
        return None
    return max(counts, key=lambda k: (counts[k], -_TIE_ORDER.index(k)))


def _bounds(values: list[str], col_type: str) -> tuple[object, object]:
    if not values or col_type == "bool":
        return None, None
    if col_type in ("int", "float"):
        nums = [int(v) if col_type == "int" else float(v) for v in values]
        return min(nums), max(nums)
    return min(values), max(values)


def _sniff_dialect(text: str) -> tuple[str, str]:
    try:
        dialect = csv.Sniffer().sniff(text[:8192], delimiters=",;\t|")
        return dialect.delimiter, dialect.quotechar or '"'
    except csv.Error:
        return ",", '"'


def profile_csv(text: str, *, high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD) -> dict:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report.

    ``high_null_threshold`` is the null rate (exclusive) above which a column is
    flagged ``high_null``; it must lie within ``[0, 1]``.
    """
    if not 0.0 <= high_null_threshold <= 1.0:
        raise ValueError("high_null_threshold must be within [0, 1]")
    if text.startswith("\ufeff"):
        text = text[1:]

    delimiter, quotechar = _sniff_dialect(text)
    dialect = {"delimiter": delimiter, "quotechar": quotechar}
    if not text.strip():
        return {"dialect": dialect, "header": [], "row_count": 0, "columns": [], "anomalies": []}

    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, quotechar=quotechar)
    header: list[str] | None = None
    header_line = 1
    records: list[tuple[int, list[str]]] = []  # (1-based start line, row)
    anomalies: list[dict] = []
    while True:
        start = reader.line_num + 1
        try:
            row = next(reader)
        except StopIteration:
            break
        if not row:  # blank line
            continue
        if header is None:
            header, header_line = row, start
            continue
        records.append((start, row))

    header = header or []
    width = len(header)
    row_count = len(records)

    # Duplicate header names.
    positions: dict[str, list[int]] = defaultdict(list)
    for idx, name in enumerate(header, start=1):
        positions[name].append(idx)
    for name, pos in positions.items():
        if len(pos) > 1:
            anomalies.append(
                {"kind": "duplicate_header", "line": header_line, "name": name, "positions": pos}
            )

    # Ragged rows.
    for line, row in records:
        if len(row) != width:
            anomalies.append(
                {"kind": "ragged_row", "line": line, "expected": width, "actual": len(row)}
            )

    columns: list[dict] = []
    for index in range(width):
        cells = []  # (line, stripped value or None)
        for line, row in records:
            raw = row[index] if index < len(row) else ""
            value = raw.strip()
            cells.append((line, value if value else None))

        kinds: dict[int, str | None] = {}
        counts: Counter = Counter()
        present: list[str] = []
        distinct: set[str] = set()
        for line, value in cells:
            if value is None:
                continue
            kind = _classify(value)
            kinds[line] = kind
            counts[kind] += 1
            present.append(value)
            distinct.add(value)

        null_count = row_count - len(present)
        null_rate = round(null_count / row_count, 6) if row_count else 0.0
        col_type = _column_type(set(counts))
        dominant = _dominant(counts)
        if col_type == "float":
            bounds_vals = [v for v in present if _classify(v) in ("int", "float")]
        else:
            bounds_vals = present
        lo, hi = _bounds(bounds_vals, col_type)

        name = header[index]
        columns.append(
            {
                "index": index + 1,
                "name": name,
                "type": col_type,
                "dominant_type": dominant,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len(distinct),
                "min": lo,
                "max": hi,
            }
        )

        if row_count and null_rate > high_null_threshold:
            anomalies.append(
                {
                    "kind": "high_null",
                    "line": header_line,
                    "column": name,
                    "index": index + 1,
                    "null_rate": null_rate,
                }
            )

        for line, value in cells:
            if value is None:
                continue
            kind = kinds[line]
            if kind == dominant or (kind == "int" and dominant == "float"):
                continue
            anomalies.append(
                {
                    "kind": "type_drift",
                    "line": line,
                    "column": name,
                    "index": index + 1,
                    "value": value,
                    "expected_type": dominant,
                    "actual_type": kind,
                }
            )

    anomalies.sort(
        key=lambda a: (a["line"], _ANOMALY_ORDER[a["kind"]], a.get("index", 0), a.get("name", ""))
    )
    return {
        "dialect": dialect,
        "header": list(header),
        "row_count": row_count,
        "columns": columns,
        "anomalies": anomalies,
    }
