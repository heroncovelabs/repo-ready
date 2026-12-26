"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

``profile_csv`` parses CSV text with the stdlib :mod:`csv` module, sniffs the
dialect (delimiter and quote character), infers a type for every column
(``int``, ``float``, ``bool``, ``iso_date`` or ``string``) and reports null
rates, distinct counts and min/max bounds.  It also flags data-quality
anomalies:

* ``ragged_rows``: records whose cell count differs from the header.
* ``duplicate_headers``: header names that occur more than once.
* ``high_null_columns``: columns whose null rate reaches the threshold.
* ``type_drift``: cells that do not match their column's inferred type.

Line numbers are 1-based physical lines of the input; a record spanning
several lines (quoted newlines) is reported at the line where it starts.
The report contains only JSON-serializable values, lists columns in header
order and sorts every anomaly list, so equal input always yields an equal
report.
"""

from __future__ import annotations

import csv
import io
import re
from collections import Counter
from datetime import date
from typing import Any

TYPE_ORDER = ("int", "float", "bool", "iso_date", "string")
NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})
BOOL_TOKENS = frozenset({"true", "false", "yes", "no"})
CANDIDATE_DELIMITERS = ",;\t|"
DEFAULT_HIGH_NULL_THRESHOLD = 0.5

_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?$")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_SNIFF_LINES = 20


def classify_value(value: str) -> str | None:
    """Return the type of a single cell, or ``None`` when it is null."""
    text = value.strip()
    if text.lower() in NULL_TOKENS:
        return None
    if _INT_RE.match(text):
        return "int"
    if _FLOAT_RE.match(text):
        return "float"
    if text.lower() in BOOL_TOKENS:
        return "bool"
    if _ISO_DATE_RE.match(text):
        try:
            date.fromisoformat(text)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def sniff_dialect(text: str) -> dict[str, str]:
    """Return the delimiter and quote character detected in ``text``.

    Only the first lines are sampled and only common delimiters are
    considered; undetectable input falls back to comma and double quote.
    """
    sample = "".join(text.splitlines(keepends=True)[:_SNIFF_LINES])
    try:
        sniffed = csv.Sniffer().sniff(sample, delimiters=CANDIDATE_DELIMITERS)
    except csv.Error:
        return {"delimiter": ",", "quotechar": '"'}
    return {"delimiter": sniffed.delimiter, "quotechar": sniffed.quotechar or '"'}


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a JSON-serializable report.

    The first non-blank record is the header.  Blank lines are skipped.  Cells
    missing from short rows count as nulls; extra cells in long rows are
    ignored for column statistics.  ``delimiter`` overrides dialect sniffing.
    A column is high-null when its null rate is at least
    ``high_null_threshold``.
    """
    if not 0.0 <= high_null_threshold <= 1.0:
        raise ValueError("high_null_threshold must be between 0 and 1")
    dialect = sniff_dialect(text)
    if delimiter is not None:
        dialect["delimiter"] = delimiter

    records = _read_records(text, dialect)
    if not records:
        return _report(dialect, [], 0, [], [], [], [])

    header_line, header = records[0]
    rows = records[1:]
    width = len(header)

    duplicate_headers = _duplicate_headers(header, header_line)
    ragged_rows = [
        {"line": line, "expected": width, "actual": len(cells)}
        for line, cells in rows
        if len(cells) != width
    ]

    columns: list[dict[str, Any]] = []
    high_null_columns: list[dict[str, Any]] = []
    type_drift: list[dict[str, Any]] = []
    for index, name in enumerate(header):
        cells = [(line, cells[index] if index < len(cells) else "") for line, cells in rows]
        column, drift = _profile_column(index, name, cells)
        columns.append(column)
        type_drift.extend(drift)
        if rows and column["null_rate"] >= high_null_threshold:
            high_null_columns.append(
                {"column": name, "index": index, "null_rate": column["null_rate"]}
            )
    type_drift.sort(key=lambda item: (item["line"], item["index"]))

    return _report(
        dialect, columns, len(rows), duplicate_headers, ragged_rows, high_null_columns, type_drift
    )


def _read_records(text: str, dialect: dict[str, str]) -> list[tuple[int, list[str]]]:
    reader = csv.reader(
        io.StringIO(text, newline=""),
        delimiter=dialect["delimiter"],
        quotechar=dialect["quotechar"],
    )
    records: list[tuple[int, list[str]]] = []
    start = 1
    for cells in reader:
        if cells:
            records.append((start, cells))
        start = reader.line_num + 1
    return records


def _duplicate_headers(header: list[str], line: int) -> list[dict[str, Any]]:
    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header):
        positions.setdefault(name, []).append(index)
    return [
        {"column": name, "indexes": indexes, "line": line}
        for name, indexes in positions.items()
        if len(indexes) > 1
    ]


def _profile_column(
    index: int, name: str, cells: list[tuple[int, str]]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    kinds = [(line, value.strip(), classify_value(value)) for line, value in cells]
    counts = Counter(kind for _, _, kind in kinds if kind is not None)
    inferred = _infer_type(counts)

    conforming: list[str] = []
    drift: list[dict[str, Any]] = []
    for line, value, kind in kinds:
        if kind is None:
            continue
        if _conforms(kind, inferred):
            conforming.append(value)
        else:
            drift.append(
                {"line": line, "column": name, "index": index, "expected": inferred, "actual": kind}
            )

    null_count = len(kinds) - sum(counts.values())
    minimum, maximum = _bounds(inferred, conforming)
    column = {
        "name": name,
        "index": index,
        "type": inferred,
        "type_counts": {kind: counts[kind] for kind in TYPE_ORDER if counts[kind]},
        "null_count": null_count,
        "null_rate": round(null_count / len(kinds), 6) if kinds else 0.0,
        "distinct_count": len({value for _, value, kind in kinds if kind is not None}),
        "min": minimum,
        "max": maximum,
    }
    return column, drift


def _infer_type(counts: Counter[str]) -> str:
    """Pick the dominant type; ints widen to floats, ties go to the later type."""
    if not counts:
        return "string"
    merged = Counter(counts)
    if merged["float"]:
        merged["float"] += merged.pop("int", 0)
    return max(merged, key=lambda kind: (merged[kind], TYPE_ORDER.index(kind)))


def _conforms(kind: str, inferred: str) -> bool:
    return kind == inferred or inferred == "string" or (kind == "int" and inferred == "float")


def _bounds(inferred: str, values: list[str]) -> tuple[Any, Any]:
    if not values or inferred == "bool":
        return None, None
    if inferred == "int":
        numbers: list[Any] = [int(value) for value in values]
    elif inferred == "float":
        numbers = [float(value) for value in values]
    else:
        numbers = values
    return min(numbers), max(numbers)


def _report(
    dialect: dict[str, str],
    columns: list[dict[str, Any]],
    row_count: int,
    duplicate_headers: list[dict[str, Any]],
    ragged_rows: list[dict[str, Any]],
    high_null_columns: list[dict[str, Any]],
    type_drift: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "dialect": dialect,
        "row_count": row_count,
        "column_count": len(columns),
        "columns": columns,
        "anomalies": {
            "duplicate_headers": duplicate_headers,
            "ragged_rows": ragged_rows,
            "high_null_columns": high_null_columns,
            "type_drift": type_drift,
        },
    }
