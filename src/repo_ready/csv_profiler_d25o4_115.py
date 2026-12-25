"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

``profile_csv`` parses CSV text with the stdlib :mod:`csv` module, infers a
type for every column (``int``, ``float``, ``bool``, ``iso_date`` or
``string``) and reports null rates, distinct counts and min/max bounds.  It
also flags data-quality anomalies:

* ``duplicate_header`` - a header name used by more than one column;
* ``ragged_row`` - a data row whose field count differs from the header;
* ``type_drift`` - a non-null value whose type differs from its column type;
* ``high_null`` - a column whose null rate reaches the configured threshold.

Line numbers are 1-based physical lines of the input, so a record spanning
several lines (quoted newlines) is reported at the line where it starts.
Blank lines are skipped.  Cells missing from short rows count as nulls and
extra cells in long rows are ignored when profiling columns.

A column's type is its dominant value kind; ints are folded into floats when
the column holds any float.  Ties are broken in the order ``int``, ``float``,
``bool``, ``iso_date``, ``string``.  Columns without any non-null value are
typed ``string``.  Min/max bounds only consider values matching the column
type.  The report contains only JSON-serializable built-in values, columns
are listed in header order and anomalies in reading order, followed by
``high_null`` anomalies in column order.
"""

from __future__ import annotations

import csv
import io
import math
import re
from collections import Counter
from datetime import date
from typing import Any

TYPE_ORDER = ("int", "float", "bool", "iso_date", "string")
DEFAULT_NULL_TOKENS = frozenset({"", "na", "n/a", "nan", "null", "none"})
DEFAULT_HIGH_NULL_THRESHOLD = 0.5

_BOM = chr(0xFEFF)
_SNIFF_DELIMITERS = ",;\t|"
_SNIFF_SAMPLE_CHARS = 64 * 1024
_BOOL_TOKENS = {"true": True, "false": False, "yes": True, "no": False}
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def classify_value(value: str, null_tokens: frozenset[str] = DEFAULT_NULL_TOKENS) -> str | None:
    """Return the type name of a single cell, or ``None`` when it is null."""
    text = value.strip()
    if text.lower() in null_tokens:
        return None
    if _INT_RE.fullmatch(text):
        return "int"
    if _FLOAT_RE.fullmatch(text) and math.isfinite(float(text)):
        return "float"
    if text.lower() in _BOOL_TOKENS:
        return "bool"
    if _ISO_DATE_RE.fullmatch(text):
        try:
            date.fromisoformat(text)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def detect_delimiter(text: str) -> str:
    """Sniff the field delimiter among ``, ; TAB |``, defaulting to a comma."""
    try:
        dialect = csv.Sniffer().sniff(text[:_SNIFF_SAMPLE_CHARS], delimiters=_SNIFF_DELIMITERS)
    except csv.Error:
        return ","
    return dialect.delimiter


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    null_tokens: frozenset[str] = DEFAULT_NULL_TOKENS,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a JSON-serializable report.

    ``delimiter`` overrides sniffing.  ``null_tokens`` are compared
    case-insensitively against stripped cell values.  A column is flagged
    ``high_null`` when it has data rows and its null rate is at least
    ``high_null_threshold``.
    """
    if not 0.0 <= high_null_threshold <= 1.0:
        raise ValueError("high_null_threshold must be between 0 and 1")
    text = text.removeprefix(_BOM)
    null_tokens = frozenset(token.lower() for token in null_tokens)
    if delimiter is None:
        delimiter = detect_delimiter(text)

    records = _read_records(text, delimiter)
    if not records:
        return {
            "dialect": {"delimiter": delimiter},
            "header_line": None,
            "row_count": 0,
            "columns": [],
            "anomalies": [],
        }

    header_line, header_row = records[0]
    names = [name.strip() for name in header_row]
    anomalies = _duplicate_header_anomalies(names, header_line)

    # Per column: list of (line, raw stripped value, kind) for non-null cells.
    cells: list[list[tuple[int, str, str]]] = [[] for _ in names]
    null_lines: list[list[int]] = [[] for _ in names]
    rows = records[1:]
    ragged: list[dict[str, Any]] = []
    for line, row in rows:
        if len(row) != len(names):
            ragged.append(
                {"kind": "ragged_row", "line": line, "expected": len(names), "actual": len(row)}
            )
        for index in range(len(names)):
            raw = row[index] if index < len(row) else ""
            kind = classify_value(raw, null_tokens)
            if kind is None:
                null_lines[index].append(line)
            else:
                cells[index].append((line, raw.strip(), kind))

    columns = [
        _profile_column(index, name, cells[index], len(null_lines[index]), len(rows))
        for index, name in enumerate(names)
    ]
    # Row-level anomalies in reading order; per line, ragged first, then drift by column.
    anomalies.extend(
        sorted(
            ragged + _type_drift_anomalies(columns, cells),
            key=lambda anomaly: (anomaly["line"], anomaly.get("index", -1)),
        )
    )
    for column in columns:
        if rows and column["null_rate"] >= high_null_threshold:
            anomalies.append(
                {
                    "kind": "high_null",
                    "column": column["name"],
                    "index": column["index"],
                    "null_rate": column["null_rate"],
                    "lines": null_lines[column["index"]],
                }
            )

    return {
        "dialect": {"delimiter": delimiter},
        "header_line": header_line,
        "row_count": len(rows),
        "columns": columns,
        "anomalies": anomalies,
    }


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return non-blank records paired with their 1-based starting line."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records: list[tuple[int, list[str]]] = []
    previous_line = 0
    for row in reader:
        start_line = previous_line + 1
        previous_line = reader.line_num
        if row:
            records.append((start_line, row))
    return records


def _duplicate_header_anomalies(names: list[str], line: int) -> list[dict[str, Any]]:
    positions: dict[str, list[int]] = {}
    for index, name in enumerate(names):
        positions.setdefault(name, []).append(index)
    return [
        {"kind": "duplicate_header", "line": line, "column": name, "indices": indices}
        for name, indices in positions.items()
        if len(indices) > 1
    ]


def _column_type(kinds: Counter[str]) -> str:
    if not kinds:
        return "string"
    counts = Counter(kinds)
    if "float" in counts and "int" in counts:
        counts["float"] += counts.pop("int")
    return min(counts, key=lambda kind: (-counts[kind], TYPE_ORDER.index(kind)))


def _matches(kind: str, column_type: str) -> bool:
    return kind == column_type or (kind == "int" and column_type == "float")


def _convert(raw: str, column_type: str) -> Any:
    if column_type == "int":
        return int(raw)
    if column_type == "float":
        return float(raw)
    if column_type == "bool":
        return _BOOL_TOKENS[raw.lower()]
    return raw


def _profile_column(
    index: int,
    name: str,
    cells: list[tuple[int, str, str]],
    null_count: int,
    row_count: int,
) -> dict[str, Any]:
    kinds = Counter(kind for _, _, kind in cells)
    column_type = _column_type(kinds)
    values = [_convert(raw, column_type) for _, raw, kind in cells if _matches(kind, column_type)]
    return {
        "index": index,
        "name": name,
        "type": column_type,
        "null_count": null_count,
        "null_rate": round(null_count / row_count, 6) if row_count else 0.0,
        "distinct_count": len({raw for _, raw, _ in cells}),
        "min": min(values) if values else None,
        "max": max(values) if values else None,
        "type_counts": {kind: kinds[kind] for kind in TYPE_ORDER if kinds[kind]},
    }


def _type_drift_anomalies(
    columns: list[dict[str, Any]], cells: list[list[tuple[int, str, str]]]
) -> list[dict[str, Any]]:
    drifts = []
    for column, column_cells in zip(columns, cells):
        for line, raw, kind in column_cells:
            if not _matches(kind, column["type"]):
                drifts.append(
                    {
                        "kind": "type_drift",
                        "line": line,
                        "column": column["name"],
                        "index": column["index"],
                        "expected": column["type"],
                        "actual": kind,
                        "value": raw,
                    }
                )
    return drifts
