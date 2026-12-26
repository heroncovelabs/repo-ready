"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

``profile_csv`` takes CSV text and returns a plain, JSON-serializable dict
built with the standard :mod:`csv` module only.  The report contains:

* ``dialect`` - the delimiter used (sniffed from ``,;\\t|`` unless given);
* ``row_count`` / ``column_count`` - data rows (blank lines skipped) and header width;
* ``columns`` - one entry per header column, in header order, with the inferred
  type, null count/rate, distinct count, min/max bounds and drift count;
* ``anomalies`` - ragged rows, duplicate header names, high-null columns and
  type-drift cells, each with exact 1-based line numbers where applicable.

Typing rules
------------
A non-null cell (after stripping whitespace; an empty cell is null) is classified
as ``bool`` (true/false, any case), ``int``, ``float`` (finite decimal or
exponent notation), ``iso_date`` (strict ``YYYY-MM-DD`` calendar date) or
``string``.  Once a column holds at least one float, its int cells count as
float.  The most common resulting type decides the column type; ties go to the
more general type (``bool < iso_date < int < float < string``).  Every other
non-null cell is type drift and is reported with its line.  A column with no
non-null cells is reported as ``string``.

Blank lines (empty, or a single whitespace-only field) are skipped and not
counted as rows.

Ragged rows: a data row whose width differs from the header.  Missing cells of
a short row count as nulls; extra cells of a long row are ignored for profiling.
"""

from __future__ import annotations

import csv
import io
import math
import re
from collections import Counter
from datetime import date
from typing import Any

DEFAULT_DELIMITERS = (",", ";", "\t", "|")
DEFAULT_NULL_THRESHOLD = 0.5

# Tie-break priority: later entries are more general and win ties.
TYPE_PRIORITY = ("bool", "iso_date", "int", "float", "string")

_BOOL_VALUES = frozenset({"true", "false"})
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _classify(value: str) -> str:
    """Return the raw type of a stripped, non-empty cell value."""
    if value.lower() in _BOOL_VALUES:
        return "bool"
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value) and math.isfinite(float(value)):
        return "float"
    if _DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _is_blank(row: list[str]) -> bool:
    """A blank line: no fields, or a single whitespace-only field."""
    return not row or (len(row) == 1 and not row[0].strip())


def _rows(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, row)`` for every non-blank record of ``text``."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records: list[tuple[int, list[str]]] = []
    try:
        while True:
            start = reader.line_num + 1
            try:
                row = next(reader)
            except StopIteration:
                break
            if not _is_blank(row):
                records.append((start, row))
    except csv.Error as exc:
        raise ValueError(f"malformed CSV near line {reader.line_num + 1}: {exc}") from exc
    return records


def sniff_delimiter(text: str) -> str:
    """Pick the candidate delimiter giving the most rows of one consistent width > 1.

    Ties go to the candidate listed first in ``DEFAULT_DELIMITERS``; if no
    candidate yields a width above one, ``","`` is returned.
    """
    best = ","
    best_score: tuple[int, int] = (0, 0)
    for candidate in DEFAULT_DELIMITERS:
        try:
            rows = _rows(text, candidate)
        except ValueError:
            continue
        widths = Counter(len(row) for _, row in rows)
        if not widths:
            continue
        width, count = max(widths.items(), key=lambda item: (item[1], item[0]))
        if width <= 1:
            continue
        score = (count, width)
        if score > best_score:
            best, best_score = candidate, score
    return best


def _profile_column(
    index: int,
    name: str,
    cells: list[str | None],
    line_of: list[int],
    row_count: int,
    null_threshold: float,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Profile one column.

    ``cells`` holds one entry per data row (``None`` for missing cells).  Returns
    the column report, its drift anomalies and its high-null anomalies.
    """
    stripped: list[tuple[int, str]] = []  # (row position, stripped value) for non-null cells
    null_count = 0
    for pos, cell in enumerate(cells):
        value = "" if cell is None else cell.strip()
        if value == "":
            null_count += 1
        else:
            stripped.append((pos, value))

    raw_types = [(pos, value, _classify(value)) for pos, value in stripped]
    counts = Counter(kind for _, _, kind in raw_types)
    if counts.get("float"):
        counts["float"] += counts.pop("int", 0)  # int counts as float once float is present

    if counts:
        dominant = max(counts, key=lambda kind: (counts[kind], TYPE_PRIORITY.index(kind)))
    else:
        dominant = "string"

    def effective(kind: str) -> str:
        return "float" if kind == "int" and counts.get("float") else kind

    matching = [(pos, value) for pos, value, kind in raw_types if effective(kind) == dominant]
    drift: list[dict[str, Any]] = []
    for pos, value, kind in raw_types:
        if effective(kind) != dominant:
            drift.append(
                {
                    "line": line_of[pos],
                    "column": name,
                    "index": index,
                    "expected_type": dominant,
                    "actual_type": effective(kind),
                    "value": value,
                }
            )

    minimum: Any = None
    maximum: Any = None
    if dominant in ("int", "float"):
        numbers: list[float | int] = [
            float(v) if dominant == "float" else int(v) for _, v in matching
        ]
        if numbers:
            minimum, maximum = min(numbers), max(numbers)
    elif dominant == "iso_date" and matching:
        values = [v for _, v in matching]
        minimum, maximum = min(values), max(values)
    elif dominant == "string" and matching:
        values = [v for _, v in matching]
        minimum, maximum = min(values), max(values)

    null_rate = round(null_count / row_count, 6) if row_count else 0.0
    column = {
        "index": index,
        "name": name,
        "inferred_type": dominant,
        "null_count": null_count,
        "null_rate": null_rate,
        "distinct_count": len({value for _, value in stripped}),
        "min": minimum,
        "max": maximum,
        "matching_count": len(matching),
        "drift_count": len(drift),
    }
    high_null: list[dict[str, Any]] = []
    if row_count and null_rate > null_threshold:
        high_null.append({"column": name, "index": index, "null_rate": null_rate})
    return column, drift, high_null


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    null_threshold: float = DEFAULT_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report.

    The first non-blank record is the header.  ``null_threshold`` is the null
    rate above which a column is reported as high-null.  Empty or header-less
    input yields an empty report with no columns.  Raises ``ValueError`` for
    malformed CSV or an invalid delimiter/threshold.
    """
    if delimiter is None:
        delimiter = sniff_delimiter(text)
    if len(delimiter) != 1 or delimiter in ("\r", "\n") or delimiter == '"':
        raise ValueError("delimiter must be a single character other than CR, LF or quote")
    if not 0.0 <= null_threshold <= 1.0:
        raise ValueError("null_threshold must be between 0 and 1")

    records = _rows(text, delimiter)
    dialect = {"delimiter": delimiter, "quotechar": '"'}
    if not records:
        return {
            "dialect": dialect,
            "header_line": None,
            "row_count": 0,
            "column_count": 0,
            "columns": [],
            "anomalies": {
                "ragged_rows": [],
                "duplicate_headers": [],
                "high_null_columns": [],
                "type_drift": [],
            },
        }

    header_line, header = records[0]
    data = records[1:]
    width = len(header)

    ragged: list[dict[str, Any]] = []
    for line, row in data:
        if len(row) != width:
            ragged.append(
                {"line": line, "expected_columns": width, "actual_columns": len(row)}
            )

    seen: dict[str, list[int]] = {}
    for position, name in enumerate(header, start=1):
        seen.setdefault(name, []).append(position)
    duplicates = [
        {"name": name, "columns": positions, "line": header_line}
        for name, positions in seen.items()
        if len(positions) > 1
    ]

    line_of = [line for line, _ in data]
    columns: list[dict[str, Any]] = []
    drift_all: list[dict[str, Any]] = []
    high_null_all: list[dict[str, Any]] = []
    for index, name in enumerate(header, start=1):
        cells: list[str | None] = [
            row[index - 1] if index - 1 < len(row) else None for _, row in data
        ]
        column, drift, high_null = _profile_column(
            index, name, cells, line_of, len(data), null_threshold
        )
        columns.append(column)
        drift_all.extend(drift)
        high_null_all.extend(high_null)

    drift_all.sort(key=lambda item: (item["line"], item["index"]))
    return {
        "dialect": dialect,
        "header_line": header_line,
        "row_count": len(data),
        "column_count": width,
        "columns": columns,
        "anomalies": {
            "ragged_rows": ragged,
            "duplicate_headers": duplicates,
            "high_null_columns": high_null_all,
            "type_drift": drift_all,
        },
    }
