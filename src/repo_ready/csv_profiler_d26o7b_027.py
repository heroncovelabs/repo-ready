"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

:func:`profile_csv` takes CSV *text* and returns a JSON-serializable report:

* ``dialect``: the delimiter (sniffed from a sample unless given) and quote char.
* ``header`` / ``header_line``: the first non-blank record and its 1-based line.
* ``columns``: one profile per header column, in column order, with the
  inferred ``type`` (``int``, ``float``, ``bool``, ``iso_date`` or ``string``),
  ``null_rate``, ``null_count``, ``distinct_count``, ``min`` and ``max``.
* ``ragged_rows``: records whose field count differs from the header.
* ``duplicate_headers``: header names that occur more than once.
* ``high_null_columns``: columns whose null rate is at or above a threshold.
* ``type_drift``: non-null cells whose type differs from their column's type,
  each with its exact 1-based ``line``.

Column typing rules: every non-null cell is classified individually.  The most
common class decides the column type; ties go to the class seen first.  An
``int`` cell counts as ``float`` once the column holds at least one ``float``.
Every other non-null cell is reported as type drift.  Ragged records are
excluded from column statistics.  Blank (or whitespace-only) lines are skipped.  Cells are
whitespace-stripped before inspection.

Only the Python standard library is used and all output is deterministic.
"""

from __future__ import annotations

import csv
import datetime
import io
import re
from collections import Counter
from typing import Any

__all__ = ["profile_csv", "classify_value", "TYPE_NAMES"]

TYPE_NAMES = ("int", "float", "bool", "iso_date", "string")

DEFAULT_HIGH_NULL_THRESHOLD = 0.5
SNIFF_CANDIDATES = ",;\t|"
SNIFF_SAMPLE_CHARS = 4096

_INT_RE = re.compile(r"[+-]?[0-9]+\Z")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+\.[0-9]*|\.[0-9]+|[0-9]+)(?:[eE][+-]?[0-9]+)?\Z")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}\Z")


def classify_value(value: str) -> str | None:
    """Return the type name of one cell, or ``None`` for a null (empty) cell."""
    value = value.strip()
    if value == "":
        return None
    if value.lower() in ("true", "false"):
        return "bool"
    if _INT_RE.match(value):
        return "int"
    if _FLOAT_RE.match(value):
        return "float"
    if _DATE_RE.match(value):
        try:
            datetime.date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _sniff_delimiter(text: str) -> str:
    sample = text[:SNIFF_SAMPLE_CHARS]
    try:
        return csv.Sniffer().sniff(sample, delimiters=SNIFF_CANDIDATES).delimiter
    except csv.Error:
        return ","


def _bounds(dominant: str, matching: list[str]) -> tuple[Any, Any]:
    if not matching or dominant == "bool":
        return None, None
    if dominant == "int":
        nums = [int(v) for v in matching]
        return min(nums), max(nums)
    if dominant == "float":
        nums = [float(v) for v in matching]
        return min(nums), max(nums)
    # iso_date strings sort chronologically; string bounds are lexicographic.
    return min(matching), max(matching)


def _analyse_column(
    position: int,
    name: str,
    cells: list[tuple[int, str]],
    high_null_threshold: float,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any] | None]:
    """Profile one column. ``cells`` holds ``(line, stripped_value)`` pairs."""
    non_null = [(line, value, classify_value(value)) for line, value in cells if value != ""]

    has_float = any(kind == "float" for _, _, kind in non_null)
    effective: list[tuple[int, str, str]] = []
    for line, value, kind in non_null:
        if kind == "int" and has_float:
            kind = "float"
        effective.append((line, value, kind))

    counts: Counter[str] = Counter()
    for _, _, kind in effective:  # Counter keeps first-seen order for ties.
        counts[kind] += 1
    dominant = counts.most_common(1)[0][0] if counts else "string"

    drift = [
        {
            "line": line,
            "column": name,
            "position": position,
            "value": value,
            "expected_type": dominant,
            "actual_type": kind,
        }
        for line, value, kind in effective
        if kind != dominant
    ]

    matching = [value for _, value, kind in effective if kind == dominant]
    low, high = _bounds(dominant, matching)
    null_count = len(cells) - len(non_null)
    null_rate = null_count / len(cells) if cells else 0.0

    profile = {
        "position": position,
        "name": name,
        "type": dominant,
        "null_count": null_count,
        "null_rate": null_rate,
        "distinct_count": len({value for _, value, _ in non_null}),
        "min": low,
        "max": high,
    }
    high_null = None
    if cells and null_rate >= high_null_threshold:
        high_null = {"column": name, "position": position, "null_rate": null_rate}
    return profile, drift, high_null


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report.

    ``delimiter`` overrides dialect sniffing.  ``high_null_threshold`` is the
    null rate (0..1, inclusive) at which a column is flagged as high-null.
    """
    if not 0.0 <= high_null_threshold <= 1.0:
        raise ValueError("high_null_threshold must be between 0 and 1")
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    elif len(delimiter) != 1:
        raise ValueError("delimiter must be a single character")

    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, quotechar='"')
    header: list[str] | None = None
    header_line: int | None = None
    records: list[tuple[int, list[str]]] = []  # (start line, fields)
    prev_line = 0
    for row in reader:
        start = prev_line + 1
        prev_line = reader.line_num
        if not row or (len(row) == 1 and row[0].strip() == ""):  # blank line
            continue
        if header is None:
            header = [field.strip() for field in row]
            header_line = start
            continue
        records.append((start, row))

    report: dict[str, Any] = {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header_line": header_line,
        "header": header or [],
        "row_count": 0,
        "columns": [],
        "ragged_rows": [],
        "duplicate_headers": [],
        "high_null_columns": [],
        "type_drift": [],
    }
    if header is None:
        return report

    width = len(header)
    well_formed: list[tuple[int, list[str]]] = []
    for line, row in records:
        if len(row) != width:
            report["ragged_rows"].append(
                {"line": line, "expected_fields": width, "actual_fields": len(row)}
            )
        else:
            well_formed.append((line, [field.strip() for field in row]))
    report["row_count"] = len(well_formed)

    seen: dict[str, list[int]] = {}
    for position, name in enumerate(header, start=1):
        seen.setdefault(name, []).append(position)
    for name, positions in seen.items():
        if len(positions) > 1:
            report["duplicate_headers"].append(
                {"name": name, "positions": positions, "line": header_line}
            )

    for index, name in enumerate(header):
        position = index + 1
        cells = [(line, row[index]) for line, row in well_formed]
        profile, drift, high_null = _analyse_column(
            position, name, cells, high_null_threshold
        )
        report["columns"].append(profile)
        report["type_drift"].extend(drift)
        if high_null is not None:
            report["high_null_columns"].append(high_null)
    return report
