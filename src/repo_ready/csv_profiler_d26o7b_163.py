"""Deterministic CSV schema profiler and data-quality anomaly detector.

``profile_csv(text)`` parses CSV text with the standard :mod:`csv` module and
returns a JSON-serializable report.  Nothing is read from disk or the network.

Cell classes
------------
Every non-null cell (after stripping whitespace) is classified as one of:

* ``bool``: ``true`` or ``false`` (case-insensitive);
* ``int``: an optionally signed run of ASCII digits;
* ``float``: a finite decimal number (``1.5``, ``-2e3``, ``.5``);
* ``iso_date``: a valid calendar date written ``YYYY-MM-DD``;
* ``string``: anything else.

A cell that is empty after stripping is null.  A data row that is shorter
than the header is treated as having null cells for the missing columns.

Column type
-----------
The column type is the most common class among its non-null cells.  Once a
column holds at least one float, its int cells count as float.  Ties are
broken by the fixed order ``bool, int, float, iso_date, string``.  A column
with no non-null cells is typed ``string``.

Anomalies
---------
* ragged rows: data rows whose field count differs from the header;
* duplicate header names;
* high-null columns: null rate at or above ``high_null_threshold``;
* type drift: every non-null cell whose class differs from its column type.

Every line number is 1-based and points at the physical line where the record
starts.  Blank lines are skipped and do not count as records.  Column
``index`` values are 0-based positions in the header.

Min and max bounds and distinct counts are computed over conforming cells
only, so drifting cells do not distort the bounds.  Distinct counts include
every non-null cell.  Output lists follow header order or line order, so the
same input always gives the same report.
"""

from __future__ import annotations

import csv
import datetime
import io
import math
import re
from collections import Counter

__all__ = ["DEFAULT_HIGH_NULL_THRESHOLD", "TYPE_PRIORITY", "classify_cell", "profile_csv"]

DEFAULT_HIGH_NULL_THRESHOLD = 0.5
TYPE_PRIORITY = ("bool", "int", "float", "iso_date", "string")

_INT_RE = re.compile(r"[+-]?[0-9]+\Z")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?\Z")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}\Z")


def classify_cell(value: str) -> tuple[str, object] | None:
    """Return ``(type, parsed_value)`` for a non-null cell, or ``None`` if null."""
    text = value.strip()
    if not text:
        return None
    lowered = text.lower()
    if lowered in ("true", "false"):
        return "bool", lowered == "true"
    if _INT_RE.match(text):
        return "int", int(text)
    if _FLOAT_RE.match(text):
        number = float(text)
        if math.isfinite(number):
            return "float", number
    if _DATE_RE.match(text):
        try:
            datetime.date.fromisoformat(text)
        except ValueError:
            pass
        else:
            return "iso_date", text
    return "string", text


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank CSV record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records: list[tuple[int, list[str]]] = []
    while True:
        start = reader.line_num + 1
        try:
            row = next(reader)
        except StopIteration:
            break
        except csv.Error as exc:
            raise ValueError(f"line {start}: {exc}") from exc
        if row:
            records.append((start, row))
    return records


def _profile_column(
    index: int,
    name: str,
    cells: list[tuple[int, str]],
    row_count: int,
    high_null_threshold: float,
) -> tuple[dict, list[dict]]:
    """Profile one column. ``cells`` holds ``(line, raw_value)`` per data row."""
    classified: list[tuple[int, str, str, object]] = []  # line, text, type, value
    null_count = 0
    for line, raw in cells:
        result = classify_cell(raw)
        if result is None:
            null_count += 1
            continue
        cell_type, parsed = result
        classified.append((line, raw.strip(), cell_type, parsed))

    counts = Counter(cell_type for _, _, cell_type, _ in classified)
    has_float = counts.get("float", 0) > 0

    def effective(cell_type: str) -> str:
        return "float" if cell_type == "int" and has_float else cell_type

    merged = Counter(effective(cell_type) for cell_type in counts.elements())
    if merged:
        column_type = max(
            (t for t in TYPE_PRIORITY if merged.get(t)),
            key=lambda t: (merged[t], -TYPE_PRIORITY.index(t)),
        )
    else:
        column_type = "string"

    drift: list[dict] = []
    conforming: list[object] = []
    for line, text, cell_type, parsed in classified:
        actual = effective(cell_type)
        if actual != column_type:
            drift.append(
                {
                    "line": line,
                    "column": name,
                    "index": index,
                    "value": text,
                    "expected_type": column_type,
                    "actual_type": actual,
                }
            )
            continue
        if column_type == "float":
            conforming.append(float(parsed))
        elif column_type in ("int", "iso_date", "string"):
            conforming.append(parsed)

    minimum = maximum = None
    if conforming:
        minimum, maximum = min(conforming), max(conforming)

    distinct = len({text for _, text, _, _ in classified})
    null_rate = round(null_count / row_count, 6) if row_count else 0.0
    profile = {
        "index": index,
        "name": name,
        "type": column_type,
        "null_count": null_count,
        "null_rate": null_rate,
        "distinct_count": distinct,
        "min": minimum,
        "max": maximum,
        "drift_count": len(drift),
        "high_null": null_rate >= high_null_threshold and row_count > 0,
    }
    return profile, drift


def profile_csv(
    text: str,
    *,
    delimiter: str = ",",
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report.

    The first non-blank record is the header.  Empty input (or input with only
    blank lines) yields no columns and no rows.  Raises ``ValueError`` for an
    invalid delimiter, a threshold outside ``[0, 1]``, or malformed CSV.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if not isinstance(delimiter, str) or len(delimiter) != 1 or delimiter in "\r\n\"":
        raise ValueError("delimiter must be a single character other than CR, LF or quote")
    if isinstance(high_null_threshold, bool) or not isinstance(high_null_threshold, (int, float)):
        raise ValueError("high_null_threshold must be a number")
    if not 0 <= high_null_threshold <= 1:
        raise ValueError("high_null_threshold must be between 0 and 1")

    records = _read_records(text, delimiter)
    if not records:
        header: list[str] = []
        data: list[tuple[int, list[str]]] = []
    else:
        header = records[0][1]
        data = records[1:]
    row_count = len(data)

    ragged = [
        {"line": line, "expected": len(header), "actual": len(fields)}
        for line, fields in data
        if len(fields) != len(header)
    ]

    positions: dict[str, list[int]] = {}
    for position, name in enumerate(header):
        positions.setdefault(name, []).append(position)
    duplicates = [
        {"name": name, "line": records[0][0], "indices": idxs}
        for name, idxs in positions.items()
        if len(idxs) > 1
    ]
    duplicates.sort(key=lambda item: item["indices"][0])

    columns: list[dict] = []
    drift: list[dict] = []
    for index, name in enumerate(header):
        cells = [
            (line, fields[index] if index < len(fields) else "")
            for line, fields in data
        ]
        profile, column_drift = _profile_column(
            index, name, cells, row_count, high_null_threshold
        )
        columns.append(profile)
        drift.extend(column_drift)

    drift.sort(key=lambda item: (item["line"], item["index"]))
    high_null = [
        {"name": c["name"], "index": c["index"], "null_rate": c["null_rate"]}
        for c in columns
        if c["high_null"]
    ]
    for c in columns:
        del c["high_null"]

    return {
        "delimiter": delimiter,
        "row_count": row_count,
        "column_count": len(header),
        "columns": columns,
        "ragged_rows": ragged,
        "duplicate_headers": duplicates,
        "high_null_columns": high_null,
        "type_drift": drift,
    }
