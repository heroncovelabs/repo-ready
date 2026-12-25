"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

``profile_csv`` parses CSV text with the stdlib ``csv`` module, infers a type
for every column (``int``, ``float``, ``bool``, ``iso_date`` or ``string``),
computes null rates, distinct counts and min/max bounds, and reports anomalies
(ragged rows, duplicate header names, high-null columns and type-drift cells)
with exact 1-based physical line numbers. The returned report contains only
JSON-serializable values and is identical for identical input.
"""

from __future__ import annotations

import csv
import io
import re
from datetime import date
from typing import Any

CANDIDATE_DELIMITERS = (",", ";", "\t", "|")
NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})
DEFAULT_NULL_THRESHOLD = 0.5

# Order doubles as the tie-break precedence when picking a dominant type.
TYPE_ORDER = ("int", "float", "bool", "iso_date", "string")

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_BOOL_TOKENS = {"true": True, "false": False}


def is_null(value: str) -> bool:
    return value.strip().lower() in NULL_TOKENS


def classify_value(value: str) -> str:
    """Return the most specific type name for a single non-null cell."""
    text = value.strip()
    if _INT_RE.fullmatch(text):
        return "int"
    if _FLOAT_RE.fullmatch(text):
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


def _is_compatible(kind: str, column_type: str) -> bool:
    if column_type == "string" or kind == column_type:
        return True
    return column_type == "float" and kind == "int"


def _dominant_type(counts: dict[str, int]) -> str:
    if not counts:
        return "string"
    if set(counts) == {"int", "float"}:
        return "float"
    return max(TYPE_ORDER, key=lambda kind: (counts.get(kind, 0), -TYPE_ORDER.index(kind)))


def _convert(text: str, column_type: str) -> Any:
    if column_type == "int":
        return int(text)
    if column_type == "float":
        return float(text)
    if column_type == "bool":
        return _BOOL_TOKENS[text.lower()]
    return text


def sniff_delimiter(text: str) -> str:
    """Pick the candidate delimiter that splits the header into the most fields.

    Ties are broken by the order of ``CANDIDATE_DELIMITERS``.
    """
    first_line = text.lstrip("\r\n").splitlines()[0] if text.strip() else ""
    best, best_width = CANDIDATE_DELIMITERS[0], 1
    for delimiter in CANDIDATE_DELIMITERS:
        header = next(csv.reader([first_line], delimiter=delimiter), [])
        if len(header) > best_width:
            best, best_width = delimiter, len(header)
    return best


def _read_rows(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, cells)`` pairs, skipping blank or whitespace-only lines."""
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    rows = []
    previous_end = 0
    for cells in reader:
        start_line = previous_end + 1
        previous_end = reader.line_num
        if len(cells) > 1 or (cells and cells[0].strip()):
            rows.append((start_line, cells))
    return rows


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    null_threshold: float = DEFAULT_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` whose first non-blank row is the header.

    Short ragged rows count their missing cells as nulls; surplus cells of long
    ragged rows are ignored. A column is flagged ``high_null`` when its null
    rate is at least ``null_threshold``.
    """
    delimiter = delimiter or sniff_delimiter(text)
    rows = _read_rows(text, delimiter)
    report: dict[str, Any] = {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "row_count": 0,
        "columns": [],
        "anomalies": [],
    }
    if not rows:
        return report

    header_line, header = rows[0]
    data_rows = rows[1:]
    width = len(header)

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header):
        positions.setdefault(name, []).append(index)
    duplicates = [
        {"kind": "duplicate_header", "line": header_line, "name": name, "indices": indices}
        for name, indices in positions.items()
        if len(indices) > 1
    ]

    cells_by_column: list[list[tuple[int, str]]] = [[] for _ in range(width)]
    null_counts = [0] * width
    ragged: list[dict[str, Any]] = []
    for line, cells in data_rows:
        if len(cells) != width:
            ragged.append(
                {"kind": "ragged_row", "line": line, "expected": width, "actual": len(cells)}
            )
        for index in range(width):
            value = cells[index] if index < len(cells) else ""
            if is_null(value):
                null_counts[index] += 1
            else:
                cells_by_column[index].append((line, value.strip()))

    row_count = len(data_rows)
    columns = []
    drift: list[dict[str, Any]] = []
    high_null: list[dict[str, Any]] = []
    for index, name in enumerate(header):
        cells = cells_by_column[index]
        kinds = [classify_value(value) for _, value in cells]
        counts: dict[str, int] = {}
        for kind in kinds:
            counts[kind] = counts.get(kind, 0) + 1
        column_type = _dominant_type(counts)

        conforming = []
        for (line, value), kind in zip(cells, kinds):
            if _is_compatible(kind, column_type):
                conforming.append(_convert(value, column_type))
            else:
                drift.append(
                    {
                        "kind": "type_drift",
                        "line": line,
                        "column": name,
                        "index": index,
                        "expected": column_type,
                        "actual": kind,
                        "value": value,
                    }
                )

        null_rate = round(null_counts[index] / row_count, 6) if row_count else 0.0
        columns.append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "null_count": null_counts[index],
                "null_rate": null_rate,
                "distinct_count": len({value for _, value in cells}),
                "min": min(conforming) if conforming else None,
                "max": max(conforming) if conforming else None,
            }
        )
        if row_count and null_rate >= null_threshold:
            high_null.append(
                {"kind": "high_null", "column": name, "index": index, "null_rate": null_rate}
            )

    row_anomalies = sorted(
        ragged + drift, key=lambda item: (item["line"], item.get("index", -1))
    )
    report["row_count"] = row_count
    report["columns"] = columns
    report["anomalies"] = duplicates + row_anomalies + high_null
    return report
