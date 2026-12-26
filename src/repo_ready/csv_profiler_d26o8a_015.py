"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

``profile_csv`` reads CSV text with the stdlib :mod:`csv` module, treats the
first non-blank record as the header, and returns a JSON-serializable report:

* ``dialect``: the delimiter and quote character used to parse the text;
* ``columns``: one entry per header column, in header order, with the
  inferred type (``int``, ``float``, ``bool``, ``iso_date`` or ``string``),
  null count and rate, distinct non-null count and ``min``/``max`` bounds;
* ``anomalies``: duplicate header names, ragged rows, high-null columns and
  type-drift cells.

All line numbers are 1-based physical lines of the input and refer to the
line where a record starts, so quoted fields spanning several lines and blank
lines are accounted for.  Column indices are 1-based as well.

Type inference: each non-null cell is classified individually.  When a column
holds both ``int`` and ``float`` cells the ints are widened to ``float``.  The
column type is the most common remaining kind; a tie between kinds yields
``string``, as does a column without any non-null cell.  Cells whose kind does
not fit the column type are reported as type drift; ``string`` columns accept
every value.  Cells missing from short rows count as nulls; surplus cells of
long rows are ignored apart from the ragged-row anomaly.
"""

from __future__ import annotations

import csv
import io
import math
import re
from collections import Counter
from datetime import date
from typing import Any

TYPE_INT = "int"
TYPE_FLOAT = "float"
TYPE_BOOL = "bool"
TYPE_ISO_DATE = "iso_date"
TYPE_STRING = "string"

DEFAULT_NULL_TOKENS = frozenset({"", "na", "n/a", "nan", "none", "null"})
DEFAULT_HIGH_NULL_THRESHOLD = 0.5

_CANDIDATE_DELIMITERS = ",;\t|"
_SNIFF_SAMPLE_CHARS = 64 * 1024
_BOOL_VALUES = {"true": True, "false": False, "yes": True, "no": False}
_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?$")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    null_tokens: frozenset[str] = DEFAULT_NULL_TOKENS,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic JSON-serializable report.

    ``delimiter`` is sniffed among ``, ; TAB |`` when not given (falling back
    to a comma).  ``null_tokens`` are compared case-insensitively against
    stripped cell values.  A column is flagged as high-null when its null rate
    is at least ``high_null_threshold`` and it has at least one data row.
    """
    if not 0.0 <= high_null_threshold <= 1.0:
        raise ValueError("high_null_threshold must be between 0 and 1")
    nulls = frozenset(token.lower() for token in null_tokens)
    dialect = _detect_dialect(text, delimiter)
    records = _read_records(text, dialect)

    report: dict[str, Any] = {
        "dialect": {"delimiter": dialect.delimiter, "quotechar": dialect.quotechar},
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "anomalies": {
            "duplicate_headers": [],
            "ragged_rows": [],
            "high_null_columns": [],
            "type_drift": [],
        },
    }
    if not records:
        return report

    header_line, raw_header = records[0]
    header = [name.strip() for name in raw_header]
    rows = records[1:]
    anomalies = report["anomalies"]
    report["header_line"] = header_line
    report["row_count"] = len(rows)
    anomalies["duplicate_headers"] = _duplicate_headers(header, header_line)

    width = len(header)
    for line, row in rows:
        if len(row) != width:
            anomalies["ragged_rows"].append(
                {"line": line, "expected_fields": width, "actual_fields": len(row)}
            )

    for index, name in enumerate(header):
        cells = [(line, row[index].strip() if index < len(row) else "") for line, row in rows]
        column, drift = _profile_column(index + 1, name, cells, nulls)
        report["columns"].append(column)
        anomalies["type_drift"].extend(drift)
        if rows and column["null_rate"] >= high_null_threshold:
            anomalies["high_null_columns"].append(
                {"column": name, "index": index + 1, "null_rate": column["null_rate"]}
            )

    anomalies["type_drift"].sort(key=lambda item: (item["line"], item["index"]))
    return report


def classify_value(value: str) -> str:
    """Return the scalar type of a single non-null, stripped cell value."""
    if value.lower() in _BOOL_VALUES:
        return TYPE_BOOL
    if _INT_RE.match(value):
        return TYPE_INT
    if _FLOAT_RE.match(value) and math.isfinite(float(value)):
        return TYPE_FLOAT
    if _ISO_DATE_RE.match(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return TYPE_STRING
        return TYPE_ISO_DATE
    return TYPE_STRING


def _detect_dialect(text: str, delimiter: str | None) -> csv.Dialect:
    dialect = csv.excel()
    if delimiter is not None:
        dialect.delimiter = delimiter
        return dialect
    try:
        sniffed = csv.Sniffer().sniff(text[:_SNIFF_SAMPLE_CHARS], delimiters=_CANDIDATE_DELIMITERS)
    except csv.Error:
        return dialect
    dialect.delimiter = sniffed.delimiter
    dialect.quotechar = sniffed.quotechar or '"'
    return dialect


def _read_records(text: str, dialect: csv.Dialect) -> list[tuple[int, list[str]]]:
    """Return non-blank records paired with the 1-based line they start on."""
    reader = csv.reader(io.StringIO(text, newline=""), dialect)
    records = []
    start = 1
    for row in reader:
        if row:
            records.append((start, row))
        start = reader.line_num + 1
    return records


def _duplicate_headers(header: list[str], line: int) -> list[dict[str, Any]]:
    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header, start=1):
        positions.setdefault(name, []).append(index)
    return [
        {"column": name, "indices": indices, "line": line}
        for name, indices in positions.items()
        if len(indices) > 1
    ]


def _profile_column(
    index: int,
    name: str,
    cells: list[tuple[int, str]],
    nulls: frozenset[str],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    present = [(line, value, classify_value(value)) for line, value in cells if value.lower() not in nulls]
    kinds = Counter(kind for _, _, kind in present)
    column_type = _infer_type(kinds)
    drift = [
        {"line": line, "column": name, "index": index, "expected": column_type, "actual": kind, "value": value}
        for line, value, kind in present
        if not _fits(kind, column_type)
    ]
    bounds = [_coerce(value, column_type) for _, value, kind in present if _fits(kind, column_type)]
    null_count = len(cells) - len(present)
    column = {
        "name": name,
        "index": index,
        "type": column_type,
        "null_count": null_count,
        "null_rate": round(null_count / len(cells), 4) if cells else 0.0,
        "distinct_count": len({value for _, value, _ in present}),
        "min": min(bounds) if bounds else None,
        "max": max(bounds) if bounds else None,
        "type_counts": {kind: kinds[kind] for kind in sorted(kinds)},
    }
    return column, drift


def _infer_type(kinds: Counter[str]) -> str:
    counts = Counter(kinds)
    if TYPE_FLOAT in counts:
        counts[TYPE_FLOAT] += counts.pop(TYPE_INT, 0)
    if not counts:
        return TYPE_STRING
    top = max(counts.values())
    leaders = [kind for kind, count in counts.items() if count == top]
    return leaders[0] if len(leaders) == 1 else TYPE_STRING


def _fits(kind: str, column_type: str) -> bool:
    return column_type in (kind, TYPE_STRING) or (kind == TYPE_INT and column_type == TYPE_FLOAT)


def _coerce(value: str, column_type: str) -> Any:
    if column_type == TYPE_INT:
        return int(value)
    if column_type == TYPE_FLOAT:
        return float(value)
    if column_type == TYPE_BOOL:
        return _BOOL_VALUES[value.lower()]
    return value
