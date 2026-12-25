"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

``profile_csv`` takes CSV text and returns a JSON-serializable report with:

* the detected dialect (delimiter and quote character),
* one profile per header column, in column order, with the inferred type
  (``int``, ``float``, ``bool``, ``iso_date`` or ``string``), null rate,
  distinct count and min/max bounds,
* anomalies: ragged rows, duplicate header names, high-null columns and
  type-drift cells, each tied to exact 1-based physical line numbers.

Only the stdlib ``csv`` module is used for parsing.  A record's line number is
the physical line on which it starts, so quoted fields spanning several lines
are reported at their first line.  Short rows count their missing cells as
nulls; extra cells beyond the header width are ignored for profiling.
"""

from __future__ import annotations

import csv
import io
import re
from collections import Counter
from datetime import date
from typing import Any

TYPE_ORDER = ("bool", "int", "float", "iso_date", "string")
CANDIDATE_DELIMITERS = (",", "\t", ";", "|")
NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})
BOOL_TOKENS = {"true": True, "false": False, "yes": True, "no": False}
DEFAULT_HIGH_NULL_THRESHOLD = 0.5
SNIFF_RECORD_LIMIT = 50
BOM = chr(0xFEFF)

_KIND_ORDER = {"duplicate_header": 0, "ragged_row": 1, "type_drift": 2, "high_null": 3}
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def is_null(value: str) -> bool:
    return value.strip().lower() in NULL_TOKENS


def classify_value(value: str) -> str:
    """Return the most specific type name for a non-null cell value."""
    text = value.strip()
    if text.lower() in BOOL_TOKENS:
        return "bool"
    if _INT_RE.fullmatch(text):
        return "int"
    if _FLOAT_RE.fullmatch(text):
        return "float"
    if _ISO_DATE_RE.fullmatch(text):
        try:
            date.fromisoformat(text)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _conforms(value_type: str, column_type: str) -> bool:
    return value_type == column_type or (value_type == "int" and column_type == "float")


def _convert(text: str, column_type: str) -> Any:
    if column_type == "bool":
        return BOOL_TOKENS[text.lower()]
    if column_type == "int":
        return int(text)
    if column_type == "float":
        return float(text)
    return text


def _dominant_type(type_counts: Counter[str]) -> str:
    """Pick the majority type; ints widen into float when floats are present."""
    if not type_counts:
        return "string"
    counts = Counter(type_counts)
    if counts["float"] and counts["int"]:
        counts["float"] += counts.pop("int")
    return min(counts, key=lambda name: (-counts[name], TYPE_ORDER.index(name)))


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Parse ``text`` into ``(start_line, fields)`` pairs, skipping blank lines."""
    reader = csv.reader(io.StringIO(text), delimiter=delimiter, quotechar='"')
    records = []
    previous_line = 0
    for fields in reader:
        start_line = previous_line + 1
        previous_line = reader.line_num
        if fields:
            records.append((start_line, fields))
    return records


def sniff_delimiter(text: str) -> str:
    """Choose the candidate delimiter that yields the most consistent rows."""
    best = CANDIDATE_DELIMITERS[0]
    best_score = (0, 0)
    for delimiter in CANDIDATE_DELIMITERS:
        try:
            records = _read_records(text, delimiter)[:SNIFF_RECORD_LIMIT]
        except csv.Error:
            continue
        if not records or len(records[0][1]) < 2:
            continue
        width = len(records[0][1])
        consistent = sum(1 for _, fields in records if len(fields) == width)
        score = (consistent, width)
        if score > best_score:
            best, best_score = delimiter, score
    return best


def _profile_column(
    name: str,
    position: int,
    cells: list[tuple[int, str]],
    row_count: int,
    high_null_threshold: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    null_lines = [line for line, value in cells if is_null(value)]
    values = [(line, value.strip()) for line, value in cells if not is_null(value)]
    typed = [(line, text, classify_value(text)) for line, text in values]
    column_type = _dominant_type(Counter(value_type for _, _, value_type in typed))

    anomalies: list[dict[str, Any]] = []
    conforming = []
    for line, text, value_type in typed:
        if _conforms(value_type, column_type):
            conforming.append(_convert(text, column_type))
        elif column_type != "string":
            anomalies.append(
                {
                    "kind": "type_drift",
                    "line": line,
                    "column": name,
                    "position": position,
                    "expected": column_type,
                    "actual": value_type,
                    "value": text,
                }
            )

    null_rate = round(len(null_lines) / row_count, 6) if row_count else 0.0
    if row_count and null_rate >= high_null_threshold:
        anomalies.append(
            {
                "kind": "high_null",
                "line": None,
                "column": name,
                "position": position,
                "null_rate": null_rate,
                "lines": null_lines,
            }
        )

    profile = {
        "position": position,
        "name": name,
        "type": column_type,
        "null_count": len(null_lines),
        "null_rate": null_rate,
        "distinct_count": len({text for _, text in values}),
        "min": min(conforming) if conforming else None,
        "max": max(conforming) if conforming else None,
    }
    return profile, anomalies


def _anomaly_sort_key(anomaly: dict[str, Any]) -> tuple[int, int, int]:
    return (
        _KIND_ORDER[anomaly["kind"]],
        anomaly["line"] or 0,
        anomaly.get("position") or 0,
    )


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` whose first non-blank record is the header row.

    Columns whose null rate is at least ``high_null_threshold`` are reported
    as ``high_null`` anomalies.  The returned report is JSON-serializable and
    identical for identical inputs.
    """
    text = text.removeprefix(BOM)
    chosen = delimiter if delimiter is not None else sniff_delimiter(text)
    records = _read_records(text, chosen)

    report: dict[str, Any] = {
        "dialect": {"delimiter": chosen, "quotechar": '"'},
        "header": [],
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
    anomalies: list[dict[str, Any]] = []

    positions_by_name: dict[str, list[int]] = {}
    for position, name in enumerate(header, start=1):
        positions_by_name.setdefault(name, []).append(position)
    for name, positions in positions_by_name.items():
        if len(positions) > 1:
            anomalies.append(
                {
                    "kind": "duplicate_header",
                    "line": header_line,
                    "column": name,
                    "position": positions[0],
                    "positions": positions,
                }
            )

    for line, fields in rows:
        if len(fields) != width:
            anomalies.append(
                {
                    "kind": "ragged_row",
                    "line": line,
                    "expected": width,
                    "actual": len(fields),
                }
            )

    columns = []
    for index, name in enumerate(header):
        cells = [(line, fields[index] if index < len(fields) else "") for line, fields in rows]
        profile, column_anomalies = _profile_column(
            name, index + 1, cells, len(rows), high_null_threshold
        )
        columns.append(profile)
        anomalies.extend(column_anomalies)

    report["header"] = header
    report["row_count"] = len(rows)
    report["columns"] = columns
    report["anomalies"] = sorted(anomalies, key=_anomaly_sort_key)
    return report
