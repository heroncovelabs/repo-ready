"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

Pure standard library (:mod:`csv`).  :func:`profile_csv` takes CSV text and
returns a JSON-serializable report::

    report = profile_csv("id,price\\n1,2.5\\n2,x\\n")

Dialect
-------
The delimiter is chosen from ``, ; TAB |`` unless given explicitly: the
candidate whose header is widest and whose data rows most often match that
width wins; ties go to the earlier candidate in that list.  Quote character
is always ``"``.

Column types
------------
Non-empty cells (after stripping whitespace) are classified as ``int``,
``float``, ``bool`` (``true``/``false``, any case), ``iso_date``
(``YYYY-MM-DD`` that is a real calendar date) or ``string``.  Empty cells are
null.  The most common type among the non-null cells decides the column type;
ties go to the earlier type in :data:`TYPE_ORDER`.  Once a column holds a
float, its int cells count as float.  A column without non-null cells is
typed ``string``.

Every other non-null cell is *type drift* and is reported with its 1-based
line number, however short the column is.

Anomalies
---------
``ragged_row``
    A record whose field count differs from the header.  Ragged rows are not
    used for column statistics.
``duplicate_header``
    A header name that occurs more than once (reported once, with all column
    positions).
``high_null``
    A column whose null rate is at least ``high_null_threshold``.
``type_drift``
    A non-null cell whose type differs from its column's type.

Line numbers are 1-based physical line numbers of the record's first line,
so a quoted field spanning several lines is reported at its start.  Blank
lines are skipped but still counted.
"""

from __future__ import annotations

import csv
import datetime as _dt
import io
import math
import re
from collections import Counter
from typing import Any

__all__ = [
    "CANDIDATE_DELIMITERS",
    "DEFAULT_HIGH_NULL_THRESHOLD",
    "TYPE_ORDER",
    "profile_csv",
]

TYPE_ORDER: tuple[str, ...] = ("int", "float", "bool", "iso_date", "string")
CANDIDATE_DELIMITERS: tuple[str, ...] = (",", ";", "\t", "|")
DEFAULT_HIGH_NULL_THRESHOLD = 0.5

_KIND_RANK = {"ragged_row": 0, "duplicate_header": 1, "type_drift": 2, "high_null": 3}

_INT_RE = re.compile(r"[+-]?[0-9]+\Z")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+\.[0-9]*|\.[0-9]+|[0-9]+)(?:[eE][+-]?[0-9]+)?\Z")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}\Z")


def _classify(value: str) -> str:
    """Return the type name of one non-empty, stripped cell."""
    if _INT_RE.match(value):
        return "int"
    if _FLOAT_RE.match(value):
        return "float" if math.isfinite(float(value)) else "string"
    if value.lower() in ("true", "false"):
        return "bool"
    if _DATE_RE.match(value):
        try:
            _dt.date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _convert(value: str, kind: str) -> Any:
    """Return the Python value used for min/max bounds of a conforming cell."""
    if kind == "int":
        return int(value)
    if kind == "float":
        return float(value)
    if kind == "bool":
        return value.lower() == "true"
    return value  # iso_date (ISO text orders chronologically) and string


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records: list[tuple[int, list[str]]] = []
    while True:
        start = reader.line_num + 1
        try:
            row = next(reader)
        except StopIteration:
            break
        except csv.Error as exc:
            raise ValueError(f"malformed CSV at line {start}: {exc}") from exc
        if row:
            records.append((start, row))
    return records


def _sniff_delimiter(text: str) -> str:
    best = CANDIDATE_DELIMITERS[0]
    best_key: tuple[int, int] | None = None
    for candidate in CANDIDATE_DELIMITERS:
        records = _read_records(text, candidate)
        if not records:
            return best
        width = len(records[0][1])
        matching = sum(1 for _, row in records[1:] if len(row) == width) if width > 1 else 0
        key = (matching, width)
        if best_key is None or key > best_key:
            best, best_key = candidate, key
    return best


def _profile_column(cells: list[tuple[int, str]]) -> dict[str, Any]:
    """Profile one column; ``cells`` holds ``(line, stripped_value)`` pairs."""
    non_null = [(line, value, _classify(value)) for line, value in cells if value != ""]
    counts = Counter(kind for _, _, kind in non_null)
    if counts.get("float"):
        counts["float"] += counts.pop("int", 0)

    if counts:
        dominant = max(counts, key=lambda k: (counts[k], -TYPE_ORDER.index(k)))
    else:
        dominant = "string"
    accepted = {"int", "float"} if dominant == "float" else {dominant}

    bounds: list[Any] = []
    drift: list[tuple[int, str, str]] = []
    for line, value, kind in non_null:
        if kind in accepted:
            bounds.append(_convert(value, kind))
        else:
            drift.append((line, value, kind))

    total = len(cells)
    nulls = total - len(non_null)
    return {
        "type": dominant,
        "null_count": nulls,
        "null_rate": round(nulls / total, 6) if total else 0.0,
        "distinct_count": len({value for _, value, _ in non_null}),
        "min": min(bounds) if bounds else None,
        "max": max(bounds) if bounds else None,
        "drift": drift,
    }


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report.

    ``delimiter`` overrides dialect sniffing.  ``high_null_threshold`` (0 to 1)
    is the null rate at or above which a column is reported as ``high_null``.
    Raises :class:`TypeError` for non-string input, :class:`ValueError` for a
    bad threshold, delimiter or malformed CSV.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if not isinstance(high_null_threshold, (int, float)) or not 0 <= high_null_threshold <= 1:
        raise ValueError("high_null_threshold must be between 0 and 1")
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    elif len(delimiter) != 1:
        raise ValueError("delimiter must be a single character")

    dialect = {"delimiter": delimiter, "quotechar": '"'}
    records = _read_records(text, delimiter)
    if not records:
        return {
            "dialect": dialect,
            "header_line": None,
            "row_count": 0,
            "ragged_row_count": 0,
            "columns": [],
            "anomalies": [],
        }

    header_line, header_row = records[0]
    names = [name.strip() for name in header_row]
    width = len(names)

    well_formed: list[tuple[int, list[str]]] = []
    anomalies: list[dict[str, Any]] = []
    for line, row in records[1:]:
        if len(row) == width:
            well_formed.append((line, row))
        else:
            anomalies.append(
                {"kind": "ragged_row", "line": line, "expected_fields": width, "actual_fields": len(row)}
            )

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(names, start=1):
        positions.setdefault(name, []).append(index)
    for name, indexes in positions.items():
        if len(indexes) > 1:
            anomalies.append(
                {"kind": "duplicate_header", "line": header_line, "name": name, "columns": indexes}
            )

    columns: list[dict[str, Any]] = []
    for position, name in enumerate(names):
        cells = [(line, row[position].strip()) for line, row in well_formed]
        stats = _profile_column(cells)
        drift = stats.pop("drift")
        column = {"index": position + 1, "name": name, **stats, "drift_count": len(drift)}
        columns.append(column)
        for line, value, kind in drift:
            anomalies.append(
                {
                    "kind": "type_drift",
                    "line": line,
                    "index": position + 1,
                    "column": name,
                    "value": value,
                    "expected_type": stats["type"],
                    "observed_type": kind,
                }
            )
        if well_formed and column["null_rate"] >= high_null_threshold:
            anomalies.append(
                {
                    "kind": "high_null",
                    "index": position + 1,
                    "column": name,
                    "null_rate": column["null_rate"],
                }
            )

    anomalies.sort(key=lambda a: (a.get("line") or 0, _KIND_RANK[a["kind"]], a.get("index") or 0))
    return {
        "dialect": dialect,
        "header_line": header_line,
        "row_count": len(well_formed),
        "ragged_row_count": sum(1 for a in anomalies if a["kind"] == "ragged_row"),
        "columns": columns,
        "anomalies": anomalies,
    }
