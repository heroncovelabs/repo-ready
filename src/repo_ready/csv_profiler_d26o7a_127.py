"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

``profile_csv`` reads CSV text with the standard :mod:`csv` module only and
returns a plain :class:`dict` (JSON-serializable, columns in file order):

- ``dialect``: delimiter and quote character (sniffed from a bounded sample
  unless ``delimiter`` is given explicitly);
- ``columns``: per column the inferred type (``int``, ``float``, ``bool``,
  ``iso_date`` or ``string``), null count/rate, distinct count and min/max
  bounds;
- ``ragged_rows``: data records whose cell count differs from the header;
- ``duplicate_headers``: header names that occur more than once;
- ``high_null_columns``: columns whose null rate exceeds the threshold;
- ``type_drift``: non-null cells whose type differs from their column's type,
  each with its exact 1-based line number.

Type rules
----------
A cell is *null* when it is empty after stripping whitespace.  Otherwise its
type is the first matching rule: ``int``, ``float``, ``bool`` (``true`` /
``false``, case-insensitive), ``iso_date`` (a valid ``YYYY-MM-DD`` calendar
date) or ``string``.  The column type is the most common type among its
non-null cells; ``int`` counts as ``float`` once the column holds a float.
Ties go to the more general type (``string`` before ``iso_date``, ``float``,
``int`` and ``bool``).  Every other non-null cell is drift.  There is no
minimum share or row count required before drift is reported.

Line numbers are 1-based physical line numbers of the start of each record,
so a quoted field that spans lines is attributed to the line it starts on.
Blank and whitespace-only lines are skipped and do not count as records.  A column whose cells
are all null is reported as ``string``.
"""

from __future__ import annotations

import csv
import datetime as _datetime
import io
import re
from collections import Counter
from typing import Any

__all__ = ["profile_csv"]

_SNIFF_SAMPLE = 4096
_SNIFF_DELIMITERS = ",;\t|"
_DEFAULT_HIGH_NULL = 0.5

_INT_RE = re.compile(r"[+-]?\d+\Z")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?\Z")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}\Z")

# Lower rank wins a tie in the most-common-type vote (more general first).
_RANK = {"string": 0, "iso_date": 1, "float": 2, "int": 3, "bool": 4}


def _classify(value: str) -> str | None:
    """Return the type of a stripped cell, or ``None`` when it is null."""
    if value == "":
        return None
    if _INT_RE.match(value):
        return "int"
    if _FLOAT_RE.match(value):
        return "float"
    if value.lower() in ("true", "false"):
        return "bool"
    if _DATE_RE.match(value):
        try:
            _datetime.date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _dominant_type(types: list[str]) -> str | None:
    """Return the column type for the non-null cell types, or ``None``."""
    if not types:
        return None
    counts: Counter[str] = Counter(types)
    if "float" in counts and "int" in counts:
        counts["float"] += counts.pop("int")
    return max(counts, key=lambda t: (counts[t], -_RANK[t]))


def _conforms(cell_type: str, dominant: str) -> bool:
    if cell_type == dominant:
        return True
    return dominant == "float" and cell_type == "int"


def _bounds(values: list[str], dominant: str) -> tuple[Any, Any]:
    if not values or dominant == "bool":
        return None, None
    if dominant == "int":
        nums = [int(v) for v in values]
        return min(nums), max(nums)
    if dominant == "float":
        nums = [float(v) for v in values]
        return min(nums), max(nums)
    return min(values), max(values)


def _sniff_dialect(text: str, delimiter: str | None) -> dict[str, str]:
    if delimiter is not None:
        return {"delimiter": delimiter, "quotechar": '"'}
    sample = text[:_SNIFF_SAMPLE]
    try:
        sniffed = csv.Sniffer().sniff(sample, delimiters=_SNIFF_DELIMITERS)
        return {
            "delimiter": sniffed.delimiter,
            "quotechar": sniffed.quotechar or '"',
        }
    except csv.Error:
        return {"delimiter": ",", "quotechar": '"'}


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = _DEFAULT_HIGH_NULL,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic, JSON-ready report.

    ``delimiter`` overrides dialect sniffing.  A column is high-null when its
    null rate is strictly greater than ``high_null_threshold``.
    """
    if not 0.0 <= high_null_threshold <= 1.0:
        raise ValueError("high_null_threshold must be between 0 and 1")
    if delimiter is not None and len(delimiter) != 1:
        raise ValueError("delimiter must be a single character")

    dialect = _sniff_dialect(text, delimiter)
    reader_stream = io.StringIO(text, newline="")
    reader = csv.reader(
        reader_stream,
        delimiter=dialect["delimiter"],
        quotechar=dialect["quotechar"],
    )

    header: list[str] | None = None
    header_line: int | None = None
    records: list[tuple[int, list[str]]] = []  # (start line, cells)
    try:
        while True:
            start = reader.line_num + 1
            try:
                row = next(reader)
            except StopIteration:
                break
            if not row or (len(row) == 1 and not row[0].strip()):
                continue  # blank or whitespace-only line
            if header is None:
                header = [cell.strip() for cell in row]
                header_line = start
            else:
                records.append((start, row))
    except csv.Error as exc:
        raise ValueError(f"malformed CSV near line {reader.line_num}: {exc}") from exc

    names = header or []
    ncols = len(names)

    ragged_rows = [
        {"line": line, "expected": ncols, "actual": len(row)}
        for line, row in records
        if len(row) != ncols
    ]

    name_positions: dict[str, list[int]] = {}
    for index, name in enumerate(names):
        name_positions.setdefault(name, []).append(index)
    duplicate_headers = [
        {"name": name, "indexes": positions, "line": header_line}
        for name, positions in sorted(
            name_positions.items(), key=lambda item: item[1][0]
        )
        if len(positions) > 1
    ]

    row_count = len(records)
    columns: list[dict[str, Any]] = []
    type_drift: list[dict[str, Any]] = []
    high_null_columns: list[str] = []

    for index, name in enumerate(names):
        cells: list[tuple[int, str]] = []
        for line, row in records:
            # Short rows are padded with nulls; extra cells are not profiled.
            value = row[index].strip() if index < len(row) else ""
            cells.append((line, value))

        typed = [(line, value, _classify(value)) for line, value in cells]
        non_null = [(line, value, t) for line, value, t in typed if t is not None]
        null_count = row_count - len(non_null)
        null_rate = round(null_count / row_count, 6) if row_count else 0.0
        dominant = _dominant_type([t for _, _, t in non_null])
        if dominant is None:
            dominant = "string"

        conforming_values: list[str] = []
        for line, value, cell_type in non_null:
            if _conforms(cell_type, dominant):
                conforming_values.append(value)
            else:
                type_drift.append(
                    {
                        "line": line,
                        "column": name,
                        "index": index,
                        "value": value,
                        "expected_type": dominant,
                        "actual_type": cell_type,
                    }
                )

        minimum, maximum = _bounds(conforming_values, dominant)
        is_high_null = row_count > 0 and null_rate > high_null_threshold
        if is_high_null:
            high_null_columns.append(name)

        columns.append(
            {
                "name": name,
                "index": index,
                "inferred_type": dominant,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({value for _, value, _ in non_null}),
                "min": minimum,
                "max": maximum,
                "high_null": is_high_null,
            }
        )

    return {
        "dialect": dialect,
        "header_line": header_line,
        "row_count": row_count,
        "column_count": ncols,
        "high_null_threshold": high_null_threshold,
        "columns": columns,
        "ragged_rows": ragged_rows,
        "duplicate_headers": duplicate_headers,
        "high_null_columns": high_null_columns,
        "type_drift": type_drift,
    }
