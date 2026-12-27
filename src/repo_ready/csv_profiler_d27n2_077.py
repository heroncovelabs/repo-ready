"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

:func:`profile_csv` takes CSV text and returns a JSON-serializable report:

* ``dialect``: the delimiter (sniffed deterministically from the header and
  the first records unless given) and the quote character.
* ``columns``: one entry per header position, in column order, with the
  inferred type (``int``, ``float``, ``bool``, ``iso_date`` or ``string``),
  null and distinct counts, min/max bounds over the conforming cells, the
  header line and the lines of every empty cell.
* ``findings``: ``ragged_rows``, ``duplicate_headers``, ``high_null_columns``
  and ``type_drift``, each carrying exact 1-based line numbers.

Line numbers are the physical line on which a record starts; a record that
spans several lines (quoted newlines) is reported at its first line.

Column typing: every non-empty cell is classified on its own.  The most
common class decides the column type.  Once a column holds a float, its int
cells count as float.  Ties are resolved toward the more general type
(``string`` > ``float`` > ``int`` > ``iso_date`` > ``bool``).  Every other
non-empty cell is type drift.  Empty cells, including the missing cells of
short rows, are nulls and never count as drift.

Only the Python standard library is used; results are deterministic.
"""

from __future__ import annotations

import csv
import io
import itertools
import json
import re
from collections import Counter
from collections.abc import Iterator
from datetime import date
from typing import Any

__all__ = ["profile_csv", "to_json"]

DELIMITERS = (",", ";", "\t", "|")
DEFAULT_HIGH_NULL_THRESHOLD = 0.5

# Records inspected when sniffing the delimiter.
_SNIFF_RECORDS = 50

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")

# Tie-break rank: the higher rank wins a tie in the dominant-type vote.
_TYPE_RANK = {"string": 4, "float": 3, "int": 2, "iso_date": 1, "bool": 0}


def _records(text: str, delimiter: str) -> Iterator[tuple[int, list[str]]]:
    """Yield ``(start_line, fields)`` for every CSV record in ``text``."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, quotechar='"')
    previous = 0
    for row in reader:
        start = previous + 1
        previous = reader.line_num
        yield start, row


def _sniff_delimiter(text: str) -> str:
    """Pick the delimiter giving the most consistent, widest header."""
    best = ","
    best_score = (-1, -1)
    for candidate in DELIMITERS:
        records = [row for _, row in itertools.islice(_records(text, candidate), _SNIFF_RECORDS) if row]
        if not records:
            return ","
        width = len(records[0])
        if width < 2:
            continue
        consistent = sum(1 for row in records if len(row) == width)
        score = (consistent, width)
        if score > best_score:
            best, best_score = candidate, score
    return best


def _classify(value: str) -> str:
    """Return the type class of one non-empty, stripped cell."""
    if value.lower() in ("true", "false"):
        return "bool"
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value):
        return "float"
    if _DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _coerce(value: str, kind: str) -> Any:
    if kind == "int":
        return int(value)
    if kind == "float":
        return float(value)
    if kind == "bool":
        return value.lower() == "true"
    return value


def _profile_column(
    index: int,
    name: str,
    header_line: int,
    cells: list[tuple[int, str]],
    row_count: int,
    high_null_threshold: float,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any] | None]:
    """Profile one column from its ``(line, stripped_value)`` cells.

    Returns ``(column_report, drift_rows, high_null_finding_or_None)``.
    """
    non_null = [(line, value) for line, value in cells if value != ""]
    empty_lines = [line for line, value in cells if value == ""]
    classes = [(line, value, _classify(value)) for line, value in non_null]

    tally: Counter[str] = Counter(kind for _, _, kind in classes)
    if tally.get("float"):
        tally["float"] += tally.pop("int", 0)
    if tally:
        dominant = max(tally, key=lambda kind: (tally[kind], _TYPE_RANK[kind]))
    else:
        dominant = "string"

    drift: list[dict[str, Any]] = []
    conforming: list[Any] = []
    for line, value, kind in classes:
        effective = "float" if dominant == "float" and kind == "int" else kind
        if effective == dominant:
            conforming.append(_coerce(value, dominant))
        else:
            drift.append(
                {
                    "line": line,
                    "column": name,
                    "index": index,
                    "value": value,
                    "expected": dominant,
                    "actual": kind,
                }
            )

    null_count = len(empty_lines)
    null_rate = round(null_count / row_count, 6) if row_count else 0.0
    column = {
        "index": index,
        "name": name,
        "type": dominant,
        "header_line": header_line,
        "non_null_count": len(non_null),
        "null_count": null_count,
        "null_rate": null_rate,
        "distinct_count": len({value for _, value in non_null}),
        "min": min(conforming) if conforming else None,
        "max": max(conforming) if conforming else None,
        "empty_cell_lines": empty_lines,
    }
    high_null = None
    if row_count and null_rate >= high_null_threshold:
        high_null = {"column": name, "index": index, "null_rate": null_rate}
    return column, drift, high_null


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report.

    The first non-blank record is the header.  Data records whose field count
    differs from the header are reported as ragged; their missing cells count
    as empty and their extra cells are ignored.  A column is ``high_null`` when
    its null rate is at least ``high_null_threshold``.
    """
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    dialect = {"delimiter": delimiter, "quotechar": '"'}

    records = _records(text, delimiter)
    header_line: int | None = None
    header: list[str] = []
    for line, row in records:
        if row:
            header_line, header = line, [name.strip() for name in row]
            break
    if header_line is None:
        return {
            "dialect": dialect,
            "header_line": None,
            "row_count": 0,
            "columns": [],
            "findings": {
                "ragged_rows": [],
                "duplicate_headers": [],
                "high_null_columns": [],
                "type_drift": [],
            },
        }

    width = len(header)
    ragged: list[dict[str, Any]] = []
    grid: list[tuple[int, list[str]]] = []
    for line, row in records:
        if len(row) != width:
            ragged.append({"line": line, "expected": width, "actual": len(row)})
        grid.append((line, [cell.strip() for cell in row]))

    row_count = len(grid)
    columns: list[dict[str, Any]] = []
    drift: list[dict[str, Any]] = []
    high_null: list[dict[str, Any]] = []
    for index, name in enumerate(header):
        cells = []
        for line, row in grid:
            value = row[index] if index < len(row) else ""
            cells.append((line, value))
        column, column_drift, column_high_null = _profile_column(
            index, name, header_line, cells, row_count, high_null_threshold
        )
        columns.append(column)
        drift.extend(column_drift)
        if column_high_null is not None:
            high_null.append(column_high_null)

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header):
        positions.setdefault(name, []).append(index)
    duplicates = [
        {"name": name, "column_indexes": indexes, "line": header_line}
        for name, indexes in positions.items()
        if len(indexes) > 1
    ]

    drift.sort(key=lambda item: (item["line"], item["index"]))
    return {
        "dialect": dialect,
        "header_line": header_line,
        "row_count": row_count,
        "columns": columns,
        "findings": {
            "ragged_rows": ragged,
            "duplicate_headers": duplicates,
            "high_null_columns": high_null,
            "type_drift": drift,
        },
    }


def to_json(report: dict[str, Any]) -> str:
    """Serialize a profile report with sorted keys so output is byte-stable."""
    return json.dumps(report, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
