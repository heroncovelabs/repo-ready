"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

``profile_csv`` reads CSV text with the standard :mod:`csv` module only and
returns a plain :class:`dict` (JSON-serializable, deterministic) describing:

- the detected delimiter (or the one passed explicitly);
- per-column inferred type (``int``, ``float``, ``bool``, ``iso_date`` or
  ``string``), null rate, distinct count and min/max bounds, in column order;
- ragged rows (cell count differs from the header), with 1-based line numbers;
- duplicate header names, with their 1-based column positions;
- high-null columns (null rate at or above a threshold);
- type-drift cells, with 1-based line numbers.

Type inference rules
--------------------
Each non-null cell (whitespace-only cells are null) is classified as one of
the five kinds above.  An ``int`` cell counts as ``float`` once the column
holds at least one ``float`` cell.  The most common effective kind decides
the column type; ties go to the more general kind
(``string`` > ``iso_date`` > ``bool`` > ``float`` > ``int``).  Every other
non-null cell is *type drift* and is reported with its line.  A column with
no non-null cells is typed ``string``.

Line numbers are the 1-based physical line on which each record starts, so
they match what an editor shows even when quoted fields span lines.  Blank
lines are skipped.  For ragged rows, missing trailing cells count as nulls
and extra cells are ignored for profiling.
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

DEFAULT_HIGH_NULL_THRESHOLD = 0.5

_DELIMITER_CANDIDATES = ",;\t|"
_SNIFF_SAMPLE_CHARS = 4096
_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

# Higher rank = more general; used only to break ties between kinds.
_RANK = {"int": 0, "float": 1, "bool": 2, "iso_date": 3, "string": 4}


def _classify(value: str) -> str:
    """Return the kind of a non-null, stripped cell value."""
    if _INT_RE.match(value):
        return "int"
    if _FLOAT_RE.match(value):
        if math.isfinite(float(value)):
            return "float"
        return "string"
    if value.lower() in ("true", "false"):
        return "bool"
    if _DATE_RE.match(value):
        try:
            _datetime.date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _detect_delimiter(text: str) -> str:
    sample = text[:_SNIFF_SAMPLE_CHARS]
    try:
        return csv.Sniffer().sniff(sample, delimiters=_DELIMITER_CANDIDATES).delimiter
    except csv.Error:
        return ","


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, cells)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records: list[tuple[int, list[str]]] = []
    try:
        while True:
            start = reader.line_num + 1
            try:
                row = next(reader)
            except StopIteration:
                break
            if not row:
                continue  # blank line
            records.append((start, row))
    except csv.Error as exc:
        raise ValueError(f"malformed CSV near line {reader.line_num + 1}: {exc}") from exc
    return records


def _column_profile(
    index: int,
    name: str,
    values: list[str | None],
    drift_cells: list[tuple[int, int, str, str]],
    line_of: list[int],
    row_count: int,
) -> dict[str, Any]:
    """Build the profile for one column.

    ``values`` holds one entry per data row: the stripped cell or ``None``
    when the cell is null or missing.  Drift cells are appended to
    ``drift_cells`` as ``(line, column_index, value, actual_kind)``.
    """
    non_null = [(i, v) for i, v in enumerate(values) if v is not None]
    kinds = [(i, v, _classify(v)) for i, v in non_null]

    counts: Counter[str] = Counter(kind for _, _, kind in kinds)
    merged = counts.get("float", 0) > 0

    def effective(kind: str) -> str:
        return "float" if merged and kind == "int" else kind

    eff_counts: Counter[str] = Counter(effective(kind) for _, _, kind in kinds)
    if eff_counts:
        dominant = max(eff_counts, key=lambda k: (eff_counts[k], _RANK[k]))
    else:
        dominant = "string"

    conforming: list[str] = []
    for i, value, kind in kinds:
        eff = effective(kind)
        if eff == dominant:
            conforming.append(value)
        else:
            drift_cells.append((line_of[i], index + 1, value, eff))

    bounds_min: Any = None
    bounds_max: Any = None
    if conforming:
        if dominant in ("int", "float"):
            nums = [int(v) if dominant == "int" else float(v) for v in conforming]
            bounds_min, bounds_max = min(nums), max(nums)
        elif dominant == "iso_date":
            bounds_min, bounds_max = min(conforming), max(conforming)
        elif dominant == "string":
            bounds_min, bounds_max = min(conforming), max(conforming)

    null_count = row_count - len(non_null)
    return {
        "position": index + 1,
        "name": name,
        "inferred_type": dominant,
        "non_null_count": len(non_null),
        "null_count": null_count,
        "null_rate": (null_count / row_count) if row_count else 0.0,
        "distinct_count": len({v for _, v in non_null}),
        "min": bounds_min,
        "max": bounds_max,
    }


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report.

    ``delimiter`` overrides detection.  ``high_null_threshold`` (0..1) is the
    null rate at or above which a column is listed under
    ``high_null_columns``.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if not 0.0 <= high_null_threshold <= 1.0:
        raise ValueError("high_null_threshold must be between 0 and 1")

    if text.startswith("\ufeff"):
        text = text[1:]
    if delimiter is None:
        delimiter = _detect_delimiter(text)
    elif len(delimiter) != 1:
        raise ValueError("delimiter must be a single character")

    records = _read_records(text, delimiter)
    report: dict[str, Any] = {
        "dialect": {"delimiter": delimiter},
        "header": [],
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "ragged_rows": [],
        "duplicate_headers": [],
        "high_null_columns": [],
        "type_drift": [],
        "high_null_threshold": high_null_threshold,
    }
    if not records:
        return report

    header_line, raw_header = records[0]
    header = [cell.strip() for cell in raw_header]
    width = len(header)
    data = records[1:]
    row_count = len(data)
    line_of = [line for line, _ in data]

    report["header"] = header
    report["header_line"] = header_line
    report["row_count"] = row_count

    positions: dict[str, list[int]] = {}
    for position, name in enumerate(header, start=1):
        positions.setdefault(name, []).append(position)
    report["duplicate_headers"] = [
        {"name": name, "positions": pos}
        for name, pos in sorted(positions.items(), key=lambda item: item[1][0])
        if len(pos) > 1
    ]

    for line, row in data:
        if len(row) != width:
            report["ragged_rows"].append(
                {"line": line, "expected": width, "actual": len(row)}
            )

    drift: list[tuple[int, int, str, str]] = []
    columns: list[dict[str, Any]] = []
    for index, name in enumerate(header):
        values: list[str | None] = []
        for _, row in data:
            if index < len(row):
                cell = row[index].strip()
                values.append(cell if cell else None)
            else:
                values.append(None)
        columns.append(
            _column_profile(index, name, values, drift, line_of, row_count)
        )

    report["columns"] = columns
    report["high_null_columns"] = [
        {
            "name": col["name"],
            "position": col["position"],
            "null_rate": col["null_rate"],
        }
        for col in columns
        if row_count and col["null_rate"] >= high_null_threshold
    ]
    drift.sort(key=lambda d: (d[0], d[1]))
    report["type_drift"] = [
        {
            "line": line,
            "column": header[col_index - 1],
            "position": col_index,
            "value": value,
            "actual_type": actual,
            "expected_type": columns[col_index - 1]["inferred_type"],
        }
        for line, col_index, value, actual in drift
    ]
    return report
