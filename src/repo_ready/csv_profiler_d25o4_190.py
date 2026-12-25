"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

``profile_csv`` parses CSV text with the stdlib :mod:`csv` module and returns
a plain, JSON-serializable dict describing:

* the dialect (delimiter and quote character, sniffed unless given),
* one profile per column, in header order: inferred type (``int``, ``float``,
  ``bool``, ``iso_date`` or ``string``), null count/rate, distinct count and
  min/max bounds,
* anomalies: ragged rows, duplicate header names, high-null columns and
  type-drift cells, each tied to exact 1-based physical line numbers.

A column's type is the kind shared by a strict majority of its non-null
values (ints count towards ``float`` when floats are present); otherwise it
is ``string``. Non-null values that do not fit the inferred type are reported
as type drift and excluded from the min/max bounds. Blank lines are skipped;
missing trailing cells of short rows count as nulls and extra cells of long
rows are ignored.
"""

from __future__ import annotations

import csv
import io
import math
import re
from collections import Counter
from datetime import date
from typing import Any, Iterable

DEFAULT_NULL_TOKENS = frozenset({"", "na", "n/a", "nan", "null", "none"})
DEFAULT_HIGH_NULL_THRESHOLD = 0.5
SNIFF_DELIMITERS = ",;\t|"
SNIFF_SAMPLE_CHARS = 65536

_INT_RE = re.compile(r"[+-]?\d+\Z")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+(?=[eE]))(?:[eE][+-]?\d+)?\Z")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}\Z")
_BOOL_VALUES = {"true": True, "false": False}


def classify_value(text: str) -> tuple[str, Any]:
    """Return ``(kind, parsed)`` for a non-null, already stripped cell."""
    lowered = text.lower()
    if lowered in _BOOL_VALUES:
        return "bool", _BOOL_VALUES[lowered]
    if _INT_RE.match(text):
        return "int", int(text)
    if _FLOAT_RE.match(text):
        number = float(text)
        if math.isfinite(number):
            return "float", number
    if _DATE_RE.match(text):
        try:
            return "iso_date", date.fromisoformat(text).isoformat()
        except ValueError:
            pass
    return "string", text


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    null_tokens: Iterable[str] = DEFAULT_NULL_TOKENS,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic JSON-serializable report.

    ``null_tokens`` are matched case-insensitively against stripped cells.
    A column is flagged as high-null when its null rate exceeds
    ``high_null_threshold``.
    """
    nulls = {token.lower() for token in null_tokens}
    dialect = _detect_dialect(text, delimiter)
    reader = csv.reader(
        io.StringIO(text, newline=""),
        delimiter=dialect["delimiter"],
        quotechar=dialect["quotechar"],
    )
    rows = _read_rows(reader)
    report: dict[str, Any] = {
        "dialect": dialect,
        "row_count": max(len(rows) - 1, 0),
        "columns": [],
        "anomalies": {
            "ragged_rows": [],
            "duplicate_headers": [],
            "high_null_columns": [],
            "type_drift": [],
        },
    }
    if not rows:
        return report

    header_line, header = rows[0]
    names = [name.strip() for name in header]
    width = len(names)
    anomalies = report["anomalies"]
    anomalies["duplicate_headers"] = _duplicate_headers(names, header_line)

    cells: list[list[tuple[int, str | None]]] = [[] for _ in names]
    for line, row in rows[1:]:
        if len(row) != width:
            anomalies["ragged_rows"].append(
                {"line": line, "expected": width, "actual": len(row)}
            )
        for index in range(width):
            cells[index].append((line, row[index] if index < len(row) else None))

    row_count = report["row_count"]
    for index, name in enumerate(names):
        profile, null_lines, drift = _profile_column(index, name, cells[index], nulls)
        profile["null_rate"] = round(len(null_lines) / row_count, 6) if row_count else 0.0
        report["columns"].append(profile)
        anomalies["type_drift"].extend(drift)
        if row_count and profile["null_rate"] > high_null_threshold:
            anomalies["high_null_columns"].append(
                {
                    "column": index,
                    "name": name,
                    "null_rate": profile["null_rate"],
                    "lines": null_lines,
                }
            )
    anomalies["type_drift"].sort(key=lambda item: (item["line"], item["column"]))
    return report


def _detect_dialect(text: str, delimiter: str | None) -> dict[str, str]:
    if delimiter is not None:
        return {"delimiter": delimiter, "quotechar": '"'}
    try:
        sniffed = csv.Sniffer().sniff(text[:SNIFF_SAMPLE_CHARS], delimiters=SNIFF_DELIMITERS)
    except csv.Error:
        return {"delimiter": ",", "quotechar": '"'}
    return {"delimiter": sniffed.delimiter, "quotechar": sniffed.quotechar or '"'}


def _read_rows(reader: Any) -> list[tuple[int, list[str]]]:
    """Return non-blank records paired with the 1-based line they start on."""
    rows = []
    start = reader.line_num + 1
    for row in reader:
        if row:
            rows.append((start, row))
        start = reader.line_num + 1
    return rows


def _duplicate_headers(names: list[str], line: int) -> list[dict[str, Any]]:
    positions: dict[str, list[int]] = {}
    for index, name in enumerate(names):
        positions.setdefault(name, []).append(index)
    return [
        {"name": name, "line": line, "columns": indexes}
        for name, indexes in positions.items()
        if len(indexes) > 1
    ]


def _profile_column(
    index: int,
    name: str,
    cells: list[tuple[int, str | None]],
    nulls: set[str],
) -> tuple[dict[str, Any], list[int], list[dict[str, Any]]]:
    null_lines: list[int] = []
    values: list[tuple[int, str, str, Any]] = []
    for line, raw in cells:
        stripped = "" if raw is None else raw.strip()
        if stripped.lower() in nulls:
            null_lines.append(line)
        else:
            values.append((line, stripped, *classify_value(stripped)))

    column_type = _dominant_type([kind for _, _, kind, _ in values])
    bounds: list[Any] = []
    drift: list[dict[str, Any]] = []
    for line, stripped, kind, parsed in values:
        if column_type == "string":
            bounds.append(stripped)
        elif kind == column_type or (column_type == "float" and kind == "int"):
            bounds.append(float(parsed) if column_type == "float" else parsed)
        else:
            drift.append(
                {
                    "line": line,
                    "column": index,
                    "name": name,
                    "expected": column_type,
                    "actual": kind,
                    "value": stripped,
                }
            )

    profile = {
        "index": index,
        "name": name,
        "type": column_type,
        "null_count": len(null_lines),
        "null_rate": 0.0,
        "distinct_count": len({stripped for _, stripped, _, _ in values}),
        "min": min(bounds) if bounds else None,
        "max": max(bounds) if bounds else None,
    }
    return profile, null_lines, drift


def _dominant_type(kinds: list[str]) -> str:
    counts = Counter(kinds)
    numeric = "float" if counts["float"] else "int"
    support = {
        numeric: counts["int"] + counts["float"],
        "bool": counts["bool"],
        "iso_date": counts["iso_date"],
    }
    best = max(support, key=support.__getitem__)
    return best if support[best] * 2 > len(kinds) else "string"
