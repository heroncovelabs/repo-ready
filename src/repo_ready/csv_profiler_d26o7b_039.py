"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

``profile_csv`` parses CSV text with the standard library :mod:`csv` module
only and returns a plain :class:`dict` that can be passed to ``json.dumps``.

Report layout::

    {
      "dialect": {"delimiter": ",", "quotechar": '"'},
      "row_count": int,            # non-blank data records
      "column_count": int,         # number of header fields
      "columns": [                 # one entry per header field, in column order
        {"index", "name", "type", "null_count", "null_rate",
         "distinct_count", "min", "max", "drift_count"}
      ],
      "anomalies": {
        "ragged_rows":        [{"line", "expected", "found"}],
        "duplicate_headers":  [{"name", "columns", "lines"}],
        "high_null_columns":  [{"index", "name", "null_rate"}],
        "type_drift":         [{"line", "column", "expected_type",
                                "found_type", "value"}],
      },
    }

Rules
-----
* Lines are 1-based *physical* line numbers in the input text; a quoted field
  spanning several lines is reported at the line where its record starts.
* Blank records (empty lines) are skipped entirely and are not counted as
  rows or as ragged rows.  The first non-blank record is the header.
* A cell is *null* when it is empty or whitespace-only.  Cells that a ragged
  row lacks (short rows) count as null for that column; extra cells beyond the
  header width are ignored.
* Each non-null cell is classified as ``bool`` (``true``/``false``, any case),
  ``int`` (optionally signed digits), ``float`` (decimal or exponent notation),
  ``iso_date`` (strict ``YYYY-MM-DD`` that is a real calendar date) or
  ``string``.
* The column type is the most common class among its non-null cells.  Once a
  column holds at least one ``float`` cell, ``int`` cells count as ``float``.
  Ties are broken by the class that appears first in the column.  A column
  without non-null cells is reported as ``string``.
* Every non-null cell whose class differs from the column type is type drift
  and is reported with its line number.  No minimum share or row count is
  required for drift to be reported.
* ``min``/``max`` are computed over the conforming cells: numbers for
  ``int``/``float``, ISO strings for ``iso_date``, lexicographic strings for
  ``string`` and ``None`` for ``bool``.
* Dialect detection (when ``delimiter`` is not given) scores each candidate
  among ``, ; <tab> |`` by how many records have the header's field count
  (the header must have more than one field).  Ties and no-match fall back to
  the candidate order, i.e. ``,``.
"""

from __future__ import annotations

import csv
import datetime as _datetime
import io
import re
from collections import Counter
from typing import Any

__all__ = ["profile_csv"]

_CANDIDATE_DELIMITERS = (",", ";", "\t", "|")
_BOOL_VALUES = {"true", "false"}
_INT_RE = re.compile(r"[+-]?[0-9]+")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+\.[0-9]*|\.[0-9]+|[0-9]+)(?:[eE][+-]?[0-9]+)?")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_BOM = "\ufeff"


def _classify(value: str) -> str:
    """Return the class of a stripped, non-null cell value."""
    lowered = value.lower()
    if lowered in _BOOL_VALUES:
        return "bool"
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value):
        return "float"
    if _DATE_RE.fullmatch(value):
        try:
            _datetime.date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Parse non-blank records as ``(start_line, fields)`` pairs."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    out: list[tuple[int, list[str]]] = []
    prev_end = 0
    for fields in reader:
        start = prev_end + 1
        prev_end = reader.line_num
        if not fields or (len(fields) == 1 and not fields[0].strip()):
            continue
        out.append((start, fields))
    return out


def _detect_delimiter(text: str) -> str:
    best = _CANDIDATE_DELIMITERS[0]
    best_key: tuple[int, int] | None = None
    for candidate in _CANDIDATE_DELIMITERS:
        records = _records(text, candidate)
        if not records:
            continue
        header_width = len(records[0][1])
        if header_width < 2:
            continue
        matches = sum(1 for _, fields in records[1:] if len(fields) == header_width)
        key = (matches, header_width)
        if best_key is None or key > best_key:
            best, best_key = candidate, key
    return best


def _number(value: str, kind: str) -> int | float:
    return int(value) if kind == "int" else float(value)


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = 0.5,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic, JSON-ready report.

    ``delimiter`` overrides dialect detection.  Columns whose null rate is at
    least ``high_null_threshold`` are listed as high-null anomalies.
    """
    if text.startswith(_BOM):
        text = text[len(_BOM):]
    if delimiter is None:
        delimiter = _detect_delimiter(text)
    if len(delimiter) != 1:
        raise ValueError("delimiter must be a single character")

    dialect = {"delimiter": delimiter, "quotechar": '"'}
    records = _records(text, delimiter)
    if not records:
        return {
            "dialect": dialect,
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
    header = [name.strip() for name in header]
    width = len(header)
    data = records[1:]

    anomalies: dict[str, list[dict[str, Any]]] = {
        "ragged_rows": [],
        "duplicate_headers": [],
        "high_null_columns": [],
        "type_drift": [],
    }

    # Duplicate header names, reported in column order.
    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header):
        positions.setdefault(name, []).append(index)
    for name, cols in positions.items():
        if len(cols) > 1:
            anomalies["duplicate_headers"].append(
                {"name": name, "columns": [c + 1 for c in cols], "lines": [header_line]}
            )
    anomalies["duplicate_headers"].sort(key=lambda d: d["columns"][0])

    # Collect cells per column.
    cells: list[list[str | None]] = [[] for _ in range(width)]
    for line, fields in data:
        if len(fields) != width:
            anomalies["ragged_rows"].append(
                {"line": line, "expected": width, "found": len(fields)}
            )
        for index in range(width):
            raw = fields[index].strip() if index < len(fields) else ""
            cells[index].append(raw if raw else None)

    row_count = len(data)
    columns: list[dict[str, Any]] = []
    drift: list[tuple[int, int, dict[str, Any]]] = []
    for index in range(width):
        name = header[index]
        column_cells = cells[index]
        non_null = [(row_i, v) for row_i, v in enumerate(column_cells) if v is not None]
        null_count = row_count - len(non_null)
        null_rate = round(null_count / row_count, 6) if row_count else 0.0

        kinds = [(row_i, _classify(v)) for row_i, v in non_null]
        if any(kind == "float" for _, kind in kinds):
            kinds = [(row_i, "float" if kind == "int" else kind) for row_i, kind in kinds]

        counts = Counter(kind for _, kind in kinds)
        first_seen: dict[str, int] = {}
        for pos, (_, kind) in enumerate(kinds):
            first_seen.setdefault(kind, pos)
        if counts:
            dominant = min(counts, key=lambda k: (-counts[k], first_seen[k]))
        else:
            dominant = "string"

        drift_count = 0
        conforming: list[tuple[int, str, str]] = []
        for (row_i, kind), (_, raw) in zip(kinds, non_null):
            if kind != dominant:
                drift_count += 1
                drift.append(
                    (
                        data[row_i][0],
                        index,
                        {
                            "line": data[row_i][0],
                            "column": name,
                            "expected_type": dominant,
                            "found_type": kind,
                            "value": raw,
                        },
                    )
                )
            else:
                conforming.append((row_i, kind, raw))

        min_value: Any = None
        max_value: Any = None
        if dominant in ("int", "float"):
            numbers = [_number(raw, "int" if kind == "int" else "float") for _, kind, raw in conforming]
            if numbers:
                min_value, max_value = min(numbers), max(numbers)
        elif dominant in ("iso_date", "string"):
            raws = [raw for _, _, raw in conforming]
            if raws:
                min_value, max_value = min(raws), max(raws)

        columns.append(
            {
                "index": index + 1,
                "name": name,
                "type": dominant,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({v for _, v in non_null}),
                "min": min_value,
                "max": max_value,
                "drift_count": drift_count,
            }
        )
        if row_count and null_rate >= high_null_threshold:
            anomalies["high_null_columns"].append(
                {"index": index + 1, "name": name, "null_rate": null_rate}
            )

    drift.sort(key=lambda item: (item[0], item[1]))
    anomalies["type_drift"] = [item[2] for item in drift]

    return {
        "dialect": dialect,
        "row_count": row_count,
        "column_count": width,
        "columns": columns,
        "anomalies": anomalies,
    }
