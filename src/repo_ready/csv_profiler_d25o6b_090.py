"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

``profile_csv`` reads CSV text with the stdlib :mod:`csv` module, detects the
delimiter, infers a type for every column (``int``, ``float``, ``bool``,
``iso_date`` or ``string``) and reports null rates, distinct counts and
min/max bounds.  It also flags data-quality anomalies:

* ``duplicate_header`` -- a header name used by more than one column;
* ``ragged_row`` -- a record whose cell count differs from the header;
* ``type_drift`` -- a non-null cell whose type differs from its column type;
* ``high_null`` -- a column whose null rate reaches ``null_threshold``.

Line numbers are 1-based physical lines of the input, so a record containing
quoted newlines is reported at the line where it starts.  The report is built
from plain dicts, lists, strings, numbers and booleans, so it is directly JSON
serializable, and columns are always listed in header order.
"""

from __future__ import annotations

import csv
import io
import re
from collections import Counter
from collections.abc import Iterator
from datetime import date
from typing import Any

TYPE_ORDER = ("int", "float", "bool", "iso_date", "string")
NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})
DEFAULT_DELIMITERS = ",;\t|"

_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?$")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_BOOL_VALUES = {"true": True, "false": False}


def classify_value(value: str) -> str | None:
    """Return the type name of a single cell, or ``None`` for a null cell."""
    text = value.strip()
    if text.lower() in NULL_TOKENS:
        return None
    if text.lower() in _BOOL_VALUES:
        return "bool"
    if _INT_RE.match(text):
        return "int"
    if _FLOAT_RE.match(text):
        return "float"
    if _ISO_DATE_RE.match(text):
        try:
            date.fromisoformat(text)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    null_threshold: float = 0.5,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a JSON-serializable report.

    The first non-blank record is the header.  ``delimiter`` overrides
    detection, which otherwise picks one of ``,;<tab>|`` and falls back to a
    comma.  Missing trailing cells of short rows count as nulls; extra cells
    of long rows are ignored for column statistics.
    """
    if not 0.0 <= null_threshold <= 1.0:
        raise ValueError("null_threshold must be between 0 and 1")
    text = text.removeprefix("\N{BYTE ORDER MARK}")
    chosen = delimiter or _detect_delimiter(text)
    report: dict[str, Any] = {
        "dialect": {"delimiter": chosen},
        "header_line": None,
        "row_count": 0,
        "column_count": 0,
        "columns": [],
        "anomalies": [],
    }

    records = list(_read_records(text, chosen))
    if not records:
        return report
    header_line, header = records[0]
    rows = records[1:]
    names = [name.strip() for name in header]
    width = len(names)
    report["header_line"] = header_line
    report["row_count"] = len(rows)
    report["column_count"] = width

    anomalies: list[dict[str, Any]] = report["anomalies"]
    anomalies.extend(_duplicate_header_anomalies(names, header_line))

    cells: list[list[tuple[int, str | None, str]]] = [[] for _ in names]
    for line, row in rows:
        if len(row) != width:
            anomalies.append(
                {"kind": "ragged_row", "line": line, "expected": width, "actual": len(row)}
            )
        for index in range(width):
            value = row[index].strip() if index < len(row) else ""
            cells[index].append((line, classify_value(value), value))

    for index, name in enumerate(names):
        column, drift = _profile_column(index, name, cells[index], len(rows))
        report["columns"].append(column)
        anomalies.extend(drift)

    anomalies.sort(key=lambda item: (item.get("line", 0), item.get("index", -1)))
    for column in report["columns"]:
        if rows and column["null_rate"] >= null_threshold:
            anomalies.append(
                {
                    "kind": "high_null",
                    "index": column["index"],
                    "column": column["name"],
                    "null_rate": column["null_rate"],
                }
            )
    return report


def _detect_delimiter(text: str) -> str:
    sample = "\n".join(text.splitlines()[:20])
    try:
        return csv.Sniffer().sniff(sample, delimiters=DEFAULT_DELIMITERS).delimiter
    except csv.Error:
        return ","


def _read_records(text: str, delimiter: str) -> Iterator[tuple[int, list[str]]]:
    """Yield ``(start_line, cells)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    previous_end = 0
    for row in reader:
        start = previous_end + 1
        previous_end = reader.line_num
        if row and any(cell.strip() for cell in row):
            yield start, row


def _duplicate_header_anomalies(names: list[str], line: int) -> list[dict[str, Any]]:
    counts = Counter(names)
    anomalies = []
    seen: set[str] = set()
    for name in names:
        if counts[name] > 1 and name not in seen:
            seen.add(name)
            anomalies.append(
                {
                    "kind": "duplicate_header",
                    "line": line,
                    "column": name,
                    "indices": [i for i, other in enumerate(names) if other == name],
                }
            )
    return anomalies


def _profile_column(
    index: int,
    name: str,
    cells: list[tuple[int, str | None, str]],
    row_count: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    kinds = Counter(kind for _, kind, _ in cells if kind is not None)
    if "float" in kinds and "int" in kinds:
        kinds["float"] += kinds.pop("int")
    column_type = _dominant_type(kinds)

    values = []
    drift = []
    for line, kind, raw in cells:
        if kind is None:
            continue
        if kind == "int" and column_type == "float":
            kind = "float"
        if kind == column_type:
            values.append(_parse(raw, kind))
        else:
            drift.append(
                {
                    "kind": "type_drift",
                    "line": line,
                    "index": index,
                    "column": name,
                    "expected": column_type,
                    "actual": kind,
                }
            )

    null_count = sum(1 for _, kind, _ in cells if kind is None)
    column = {
        "index": index,
        "name": name,
        "type": column_type,
        "null_count": null_count,
        "null_rate": round(null_count / row_count, 4) if row_count else 0.0,
        "distinct_count": len({raw for _, kind, raw in cells if kind is not None}),
        "min": min(values) if values else None,
        "max": max(values) if values else None,
        "type_counts": {kind: kinds[kind] for kind in TYPE_ORDER if kinds[kind]},
    }
    return column, drift


def _dominant_type(kinds: Counter[str]) -> str:
    """Return the most common type, breaking ties by ``TYPE_ORDER``."""
    if not kinds:
        return "string"
    return max(TYPE_ORDER, key=lambda kind: (kinds[kind], -TYPE_ORDER.index(kind)))


def _parse(raw: str, kind: str) -> int | float | bool | str:
    if kind == "int":
        return int(raw)
    if kind == "float":
        return float(raw)
    if kind == "bool":
        return _BOOL_VALUES[raw.lower()]
    return raw
