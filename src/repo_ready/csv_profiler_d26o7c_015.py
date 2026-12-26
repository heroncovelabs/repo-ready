"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

``profile_csv(text)`` sniffs the delimiter, treats the first non-blank record
as the header and profiles every column in header order:

- ``type``: one of ``int``, ``float``, ``bool``, ``iso_date`` or ``string``,
  chosen as the most frequent value type among non-null cells (``int`` cells
  count towards ``float`` when both appear; ties favour the more general type,
  and an all-null column is reported as ``string``);
- ``null_count`` / ``null_rate``: cells that are empty, a null token
  (``na``, ``n/a``, ``null``, ``none``, case-insensitive) or missing from a
  short row;
- ``distinct_count``: distinct non-null values;
- ``min`` / ``max``: bounds over the values that match the column type.

Anomalies carry exact 1-based physical line numbers (a quoted record spanning
several lines is reported at the line it starts on):

- ``ragged_rows``: records whose field count differs from the header's;
- ``duplicate_headers``: header names used by more than one column;
- ``high_null_columns``: columns whose null rate reaches the threshold;
- ``type_drift``: cells whose type is incompatible with the column type.

The report is a plain dict of JSON-serializable values built in a fixed
order (columns and per-column anomalies follow header order, then line), so
:func:`render_json` output is byte-for-byte reproducible.

Only the standard library is used.
"""

from __future__ import annotations

import csv
import io
import json
import re
from collections import Counter
from datetime import date
from typing import Any

__all__ = [
    "DEFAULT_HIGH_NULL_THRESHOLD",
    "NULL_TOKENS",
    "TYPE_ORDER",
    "infer_value_type",
    "profile_csv",
    "render_json",
]

TYPE_ORDER: tuple[str, ...] = ("int", "float", "bool", "iso_date", "string")
NULL_TOKENS: frozenset[str] = frozenset({"", "na", "n/a", "null", "none"})
DEFAULT_HIGH_NULL_THRESHOLD = 0.5

_CANDIDATE_DELIMITERS = ",;\t|"
_SNIFF_SAMPLE_CHARS = 8192
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_BOOL_VALUES = {"true": True, "false": False}


def infer_value_type(value: str) -> str | None:
    """Return the type name of a single cell, or ``None`` for a null cell."""
    text = value.strip()
    if text.lower() in NULL_TOKENS:
        return None
    if _INT_RE.fullmatch(text):
        return "int"
    if _FLOAT_RE.fullmatch(text):
        return "float"
    if text.lower() in _BOOL_VALUES:
        return "bool"
    if _ISO_DATE_RE.fullmatch(text):
        try:
            date.fromisoformat(text)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _compatible(value_type: str, column_type: str) -> bool:
    return value_type == column_type or (value_type, column_type) == ("int", "float")


def _convert(text: str, column_type: str) -> Any:
    if column_type == "int":
        return int(text)
    if column_type == "float":
        return float(text)
    if column_type == "bool":
        return _BOOL_VALUES[text.lower()]
    return text


def _column_type(type_counts: Counter[str]) -> str:
    counts = Counter(type_counts)
    if counts["int"] and counts["float"]:
        counts["float"] += counts.pop("int")
    counts = Counter({name: count for name, count in counts.items() if count})
    if not counts:
        return "string"
    return max(counts, key=lambda name: (counts[name], TYPE_ORDER.index(name)))


def _sniff_delimiter(text: str) -> str:
    try:
        dialect = csv.Sniffer().sniff(text[:_SNIFF_SAMPLE_CHARS], _CANDIDATE_DELIMITERS)
    except csv.Error:
        return ","
    return dialect.delimiter


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    while True:
        start_line = reader.line_num + 1
        try:
            fields = next(reader)
        except StopIteration:
            break
        if fields:
            records.append((start_line, fields))
    return records


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic JSON-serializable report.

    ``delimiter`` overrides sniffing; ``high_null_threshold`` is the null rate
    (inclusive) at which a column is reported as high-null.
    """
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    records = _read_records(text, delimiter)
    anomalies: dict[str, list[dict[str, Any]]] = {
        "ragged_rows": [],
        "duplicate_headers": [],
        "high_null_columns": [],
        "type_drift": [],
    }
    report: dict[str, Any] = {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header": [],
        "row_count": 0,
        "columns": [],
        "anomalies": anomalies,
    }
    if not records:
        return report

    header_line, raw_header = records[0]
    header = [name.strip() for name in raw_header]
    rows = records[1:]
    width = len(header)
    report["header"] = header
    report["row_count"] = len(rows)

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header, start=1):
        positions.setdefault(name, []).append(index)
    for name, indexes in positions.items():
        if len(indexes) > 1:
            anomalies["duplicate_headers"].append(
                {"name": name, "columns": indexes, "line": header_line}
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
        typed = [(line, value, infer_value_type(value)) for line, value in cells]
        present = [(line, value, kind) for line, value, kind in typed if kind is not None]
        column_type = _column_type(Counter(kind for _, _, kind in present))
        null_count = len(cells) - len(present)
        null_rate = round(null_count / len(cells), 6) if cells else 0.0

        bounds = []
        for line, value, kind in present:
            if _compatible(kind, column_type):
                bounds.append(_convert(value, column_type))
            else:
                anomalies["type_drift"].append(
                    {
                        "line": line,
                        "column": index + 1,
                        "name": name,
                        "expected": column_type,
                        "actual": kind,
                        "value": value,
                    }
                )

        report["columns"].append(
            {
                "index": index + 1,
                "name": name,
                "type": column_type,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({value for _, value, _ in present}),
                "min": min(bounds) if bounds else None,
                "max": max(bounds) if bounds else None,
            }
        )
        if cells and null_rate >= high_null_threshold:
            anomalies["high_null_columns"].append(
                {"column": index + 1, "name": name, "null_rate": null_rate}
            )
    return report


def render_json(report: dict[str, Any]) -> str:
    """Serialize a report as stable, indented JSON."""
    return json.dumps(report, indent=2, ensure_ascii=False)
