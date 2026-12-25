"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

``profile_csv`` parses CSV text with the standard library :mod:`csv` module
and returns a plain, JSON-serializable :class:`dict` describing:

- the dialect (delimiter detected from ``,``, ``\\t``, ``;`` and ``|`` unless
  one is given explicitly);
- one profile per header column, in column order, with the inferred type
  (``int``, ``float``, ``bool``, ``iso_date`` or ``string``), null count and
  rate, distinct count and min/max bounds;
- anomalies: ragged rows, duplicate header names, high-null columns and
  type-drift cells, each carrying exact 1-based physical line numbers.

The first non-blank record is the header.  Blank lines are skipped but still
counted, so line numbers always refer to the original text; a record whose
quoted fields span several lines is reported at the line where it starts.
Cells missing from short rows count as nulls and cells beyond the header
width are ignored when profiling (both are still reported as ragged rows).
"""

from __future__ import annotations

import csv
import datetime as _datetime
import io
import re
from typing import Any

__all__ = ["profile_csv"]

TYPES = ("int", "float", "bool", "iso_date", "string")
NULL_TOKENS = frozenset({"", "null", "none", "na", "n/a"})
CANDIDATE_DELIMITERS = (",", "\t", ";", "|")

_BOM = "\N{BYTE ORDER MARK}"
_SNIFF_RECORDS = 20
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _classify(value: str) -> str:
    """Return the most specific type of a stripped, non-null cell value."""
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value):
        return "float"
    if value.lower() in ("true", "false"):
        return "bool"
    if _ISO_DATE_RE.fullmatch(value):
        try:
            _datetime.date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _infer_type(type_counts: dict[str, int]) -> str:
    """Pick the dominant type; ints widen to float when floats are present.

    Ties are broken by the order of :data:`TYPES`.  A column without any
    non-null value is typed ``string``.
    """
    merged = dict(type_counts)
    if merged["float"]:
        merged["float"] += merged["int"]
        merged["int"] = 0
    best = max(TYPES, key=lambda name: (merged[name], -TYPES.index(name)))
    return best if merged[best] else "string"


def _is_compatible(kind: str, column_type: str) -> bool:
    return kind == column_type or (kind == "int" and column_type == "float")


def _bound_key(value: str, column_type: str) -> Any:
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return value.lower() == "true"
    return value


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    previous_end = 0
    for fields in reader:
        start_line = previous_end + 1
        previous_end = reader.line_num
        if fields:
            records.append((start_line, fields))
    return records


def _detect_delimiter(text: str) -> str:
    """Choose the candidate giving the most rows as wide as the header."""
    best, best_score = ",", (0, 0)
    for candidate in CANDIDATE_DELIMITERS:
        widths = [
            len(fields)
            for _, fields in _read_records(text, candidate)[:_SNIFF_RECORDS]
        ]
        if not widths or widths[0] < 2:
            continue
        score = (widths.count(widths[0]), widths[0])
        if score > best_score:
            best, best_score = candidate, score
    return best


def _empty_report(delimiter: str) -> dict[str, Any]:
    return {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header_line": None,
        "row_count": 0,
        "column_count": 0,
        "columns": [],
        "anomalies": {
            "duplicate_headers": [],
            "ragged_rows": [],
            "high_null_columns": [],
            "type_drift": [],
        },
    }


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = 0.5,
) -> dict[str, Any]:
    """Profile CSV ``text`` and report data-quality anomalies.

    A column is reported as high-null when its null rate is strictly greater
    than ``high_null_threshold``.  A type-drift cell is a non-null value whose
    type is incompatible with its column's inferred type.
    """
    if text.startswith(_BOM):
        text = text[len(_BOM):]
    if delimiter is None:
        delimiter = _detect_delimiter(text)
    records = _read_records(text, delimiter) if text.strip() else []
    if not records:
        return _empty_report(delimiter)

    header_line, raw_header = records[0]
    header = [name.strip() for name in raw_header]
    rows = records[1:]
    width = len(header)
    report = _empty_report(delimiter)
    anomalies = report["anomalies"]

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header):
        positions.setdefault(name, []).append(index)
    for name, indexes in positions.items():
        if len(indexes) > 1:
            anomalies["duplicate_headers"].append(
                {"line": header_line, "name": name, "indexes": indexes}
            )

    for line, fields in rows:
        if len(fields) != width:
            anomalies["ragged_rows"].append(
                {"line": line, "expected": width, "actual": len(fields)}
            )

    for index, name in enumerate(header):
        cells = [
            (line, fields[index].strip() if index < len(fields) else "")
            for line, fields in rows
        ]
        null_lines = [
            line for line, value in cells if value.lower() in NULL_TOKENS
        ]
        values = [
            (line, value, _classify(value))
            for line, value in cells
            if value.lower() not in NULL_TOKENS
        ]
        type_counts = dict.fromkeys(TYPES, 0)
        for _, _, kind in values:
            type_counts[kind] += 1
        column_type = _infer_type(type_counts)

        conforming = []
        for line, value, kind in values:
            if _is_compatible(kind, column_type):
                conforming.append(_bound_key(value, column_type))
            else:
                anomalies["type_drift"].append(
                    {
                        "line": line,
                        "column": name,
                        "index": index,
                        "value": value,
                        "expected": column_type,
                        "actual": kind,
                    }
                )

        null_rate = round(len(null_lines) / len(rows), 6) if rows else 0.0
        report["columns"].append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "type_counts": type_counts,
                "null_count": len(null_lines),
                "null_rate": null_rate,
                "distinct_count": len({value for _, value, _ in values}),
                "min": min(conforming) if conforming else None,
                "max": max(conforming) if conforming else None,
            }
        )
        if null_rate > high_null_threshold:
            anomalies["high_null_columns"].append(
                {
                    "column": name,
                    "index": index,
                    "null_rate": null_rate,
                    "lines": null_lines,
                }
            )

    anomalies["type_drift"].sort(key=lambda item: (item["line"], item["index"]))
    report["header_line"] = header_line
    report["row_count"] = len(rows)
    report["column_count"] = width
    return report
