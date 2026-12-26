"""Deterministic CSV schema profiler and data-quality anomaly detector.

Uses only the standard library. ``profile_csv`` takes CSV text and returns a
JSON-serializable report:

* ``columns``: one entry per header position, in header order, with the
  inferred type, null/distinct counts, min/max bounds and type-drift cells.
* ``anomalies``: ragged rows, duplicate header names, high-null columns and
  type-drift cells, each carrying exact 1-based physical line numbers.

Type inference per non-null cell (cells are stripped before classification):
``bool`` (true/false, case-insensitive), ``int``, ``float``, ``iso_date``
(YYYY-MM-DD) and ``string``. The column type is the most common cell type;
``int`` counts as ``float`` once the column holds a float. Ties are broken by
the order above (int first). Every other non-null cell is type drift.
A column with no non-null cells is typed ``string``.
"""

from __future__ import annotations

import csv
import datetime as _dt
import io
import math
import re
from collections import Counter
from typing import Any

TYPE_ORDER = ("int", "float", "bool", "iso_date", "string")

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _classify(value: str) -> str:
    """Return the cell type name for a stripped, non-empty value."""
    lowered = value.lower()
    if lowered in ("true", "false"):
        return "bool"
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value) and math.isfinite(float(value)):
        return "float"
    if _DATE_RE.fullmatch(value):
        try:
            _dt.date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _to_number(value: str, kind: str) -> int | float:
    return int(value) if kind == "int" else float(value)


def _read_rows(text: str, delimiter: str, quotechar: str):
    """Yield ``(start_line, row)`` for every non-blank CSV record."""
    reader = csv.reader(
        io.StringIO(text), delimiter=delimiter, quotechar=quotechar, strict=False
    )
    while True:
        start_line = reader.line_num + 1
        try:
            row = next(reader)
        except StopIteration:
            return
        if not row:  # blank physical line
            continue
        yield start_line, row


def profile_csv(
    text: str,
    *,
    delimiter: str = ",",
    quotechar: str = '"',
    null_threshold: float = 0.5,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report.

    The first non-blank record is the header. Data records whose cell count
    differs from the header are reported as ragged and excluded from column
    statistics. A column is high-null when its null rate is strictly greater
    than ``null_threshold``.
    """
    records = _read_rows(text, delimiter, quotechar)
    header_line: int | None = None
    header: list[str] = []
    for line, row in records:
        header_line, header = line, [cell.strip() for cell in row]
        break

    ncols = len(header)
    ragged: list[dict[str, Any]] = []
    # Per column: list of (line, stripped value) for profiled non-ragged rows.
    cells: list[list[tuple[int, str]]] = [[] for _ in range(ncols)]
    row_count = 0

    if header_line is not None:
        for line, row in records:
            if len(row) != ncols:
                ragged.append({"line": line, "expected": ncols, "actual": len(row)})
                continue
            row_count += 1
            for idx, cell in enumerate(row):
                cells[idx].append((line, cell.strip()))

    duplicate_headers = []
    seen: dict[str, list[int]] = {}
    for idx, name in enumerate(header, start=1):
        seen.setdefault(name, []).append(idx)
    for name, positions in seen.items():
        if len(positions) > 1:
            duplicate_headers.append(
                {"name": name, "line": header_line, "positions": positions}
            )

    columns: list[dict[str, Any]] = []
    drift_all: list[dict[str, Any]] = []
    high_null: list[dict[str, Any]] = []
    for idx, name in enumerate(header):
        col_cells = cells[idx]
        non_null = [(line, v, _classify(v)) for line, v in col_cells if v != ""]
        null_count = len(col_cells) - len(non_null)
        null_rate = (null_count / len(col_cells)) if col_cells else 0.0

        counts = Counter(kind for _, _, kind in non_null)
        if counts.get("float"):
            counts["float"] += counts.pop("int", 0)
        if counts:
            dominant = max(
                counts, key=lambda k: (counts[k], -TYPE_ORDER.index(k))
            )
        else:
            dominant = "string"

        def conforms(kind: str) -> bool:
            return kind == dominant or (dominant == "float" and kind == "int")

        drift = [
            {"line": line, "value": v, "observed_type": kind}
            for line, v, kind in non_null
            if not conforms(kind)
        ]
        conforming = [(v, kind) for _, v, kind in non_null if conforms(kind)]

        if dominant in ("int", "float"):
            numbers = [_to_number(v, kind) for v, kind in conforming]
            min_v = min(numbers) if numbers else None
            max_v = max(numbers) if numbers else None
        elif dominant == "bool":
            min_v = max_v = None
        else:  # iso_date and string compare correctly lexically
            values = [v for v, _ in conforming]
            min_v = min(values) if values else None
            max_v = max(values) if values else None

        distinct = len({v for _, v in col_cells if v != ""})
        column = {
            "name": name,
            "position": idx + 1,
            "inferred_type": dominant,
            "null_count": null_count,
            "null_rate": round(null_rate, 6),
            "distinct_count": distinct,
            "min": min_v,
            "max": max_v,
            "drift_count": len(drift),
        }
        columns.append(column)
        for d in drift:
            drift_all.append({"column": name, "position": idx + 1, **d})
        if null_rate > null_threshold:
            high_null.append(
                {"column": name, "position": idx + 1, "null_rate": column["null_rate"]}
            )

    drift_all.sort(key=lambda d: (d["line"], d["position"]))
    return {
        "dialect": {"delimiter": delimiter, "quotechar": quotechar},
        "header_line": header_line,
        "row_count": row_count,
        "column_count": ncols,
        "columns": columns,
        "anomalies": {
            "ragged_rows": ragged,
            "duplicate_headers": duplicate_headers,
            "high_null_columns": high_null,
            "type_drift": drift_all,
        },
    }
