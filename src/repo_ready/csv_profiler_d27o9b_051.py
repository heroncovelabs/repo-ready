"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

``profile_csv`` parses CSV text with the stdlib :mod:`csv` module, treats the
first non-blank record as the header, and returns a JSON-serializable report:

* ``dialect``: the delimiter and quote character used for parsing.
* ``columns``: one profile per header column, in header order, with the
  inferred type (``int``, ``float``, ``bool``, ``iso_date`` or ``string``),
  null rate, distinct count and min/max bounds.
* ``anomalies``: ragged rows, duplicate header names, high-null columns and
  type-drift cells, each tagged with the exact 1-based physical line on which
  the offending record starts.
"""

from __future__ import annotations

import csv
import io
import json
import re
from collections import Counter
from datetime import date
from typing import Any

TYPE_ORDER = ("int", "float", "bool", "iso_date", "string")
DEFAULT_NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})
CANDIDATE_DELIMITERS = ",;\t|"
SNIFF_SAMPLE_CHARS = 8192

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_BOOL_VALUES = {"true": True, "false": False}


def classify_value(value: str) -> str:
    """Return the most specific type name for a non-null, stripped cell."""
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value):
        return "float"
    if value.lower() in _BOOL_VALUES:
        return "bool"
    if _ISO_DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _infer_type(kind_counts: Counter[str]) -> str:
    """Pick the dominant type; ints count towards float when floats appear."""
    if not kind_counts:
        return "string"
    counts = dict(kind_counts)
    if counts.get("float") and counts.get("int"):
        counts["float"] += counts.pop("int")
    best = max(counts.values())
    return next(kind for kind in TYPE_ORDER if counts.get(kind) == best)


def _is_compatible(kind: str, column_type: str) -> bool:
    return kind == column_type or (kind == "int" and column_type == "float")


def _bound_value(value: str, column_type: str) -> Any:
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return _BOOL_VALUES[value.lower()]
    return value


def _detect_dialect(text: str, delimiter: str | None) -> tuple[str, str]:
    if delimiter is not None:
        return delimiter, '"'
    try:
        sniffed = csv.Sniffer().sniff(text[:SNIFF_SAMPLE_CHARS], delimiters=CANDIDATE_DELIMITERS)
    except csv.Error:
        return ",", '"'
    return sniffed.delimiter, sniffed.quotechar or '"'


def _read_records(text: str, delimiter: str, quotechar: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, cells)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text), delimiter=delimiter, quotechar=quotechar)
    records: list[tuple[int, list[str]]] = []
    previous_line = 0
    for cells in reader:
        start_line = previous_line + 1
        previous_line = reader.line_num
        if cells and any(cell.strip() for cell in cells):
            records.append((start_line, cells))
    return records


def _anomaly(kind: str, line: int, column: str | None, message: str) -> dict[str, Any]:
    return {"kind": kind, "line": line, "column": column, "message": message}


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    null_threshold: float = 0.5,
    null_tokens: frozenset[str] = DEFAULT_NULL_TOKENS,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report.

    ``delimiter`` overrides dialect sniffing. Columns whose null rate is strictly
    greater than ``null_threshold`` are reported as ``high_null``. Cells whose
    stripped, lower-cased value is in ``null_tokens`` count as null, as do cells
    missing from short rows.
    """
    delimiter, quotechar = _detect_dialect(text, delimiter)
    records = _read_records(text, delimiter, quotechar)
    report: dict[str, Any] = {
        "dialect": {"delimiter": delimiter, "quotechar": quotechar},
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "anomalies": [],
    }
    if not records:
        return report

    header_line, raw_header = records[0]
    header = [name.strip() for name in raw_header]
    rows = records[1:]
    width = len(header)
    report["header_line"] = header_line
    report["row_count"] = len(rows)
    # Anomalies are collected with a column-index sort key; -1 means "whole row".
    keyed: list[tuple[int, int, dict[str, Any]]] = []

    first_index: dict[str, int] = {}
    for index, name in enumerate(header):
        if name in first_index:
            message = f"header {name!r} at column {index + 1} duplicates column {first_index[name] + 1}"
            keyed.append((header_line, index, _anomaly("duplicate_header", header_line, name, message)))
        else:
            first_index[name] = index

    for line, cells in rows:
        if len(cells) != width:
            message = f"expected {width} fields, found {len(cells)}"
            keyed.append((line, -1, _anomaly("ragged_row", line, None, message)))

    for index, name in enumerate(header):
        values: list[tuple[int, str, str]] = []
        null_count = 0
        for line, cells in rows:
            value = cells[index].strip() if index < len(cells) else ""
            if value.lower() in null_tokens:
                null_count += 1
            else:
                values.append((line, value, classify_value(value)))

        column_type = _infer_type(Counter(kind for _, _, kind in values))
        bounds: list[Any] = []
        for line, value, kind in values:
            if _is_compatible(kind, column_type):
                bounds.append(_bound_value(value, column_type))
            else:
                message = f"value {value!r} is {kind}, column type is {column_type}"
                keyed.append((line, index, _anomaly("type_drift", line, name, message)))

        null_rate = round(null_count / len(rows), 4) if rows else 0.0
        if null_rate > null_threshold:
            message = f"null rate {null_rate} exceeds threshold {null_threshold}"
            keyed.append((header_line, index, _anomaly("high_null", header_line, name, message)))

        report["columns"].append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({value for _, value, _ in values}),
                "min": min(bounds) if bounds else None,
                "max": max(bounds) if bounds else None,
            }
        )

    keyed.sort(key=lambda item: (item[0], item[1], item[2]["kind"]))
    report["anomalies"] = [anomaly for _, _, anomaly in keyed]
    return report


def profile_csv_json(text: str, **kwargs: Any) -> str:
    """Return :func:`profile_csv` output as stable, indented JSON."""
    return json.dumps(profile_csv(text, **kwargs), indent=2)
