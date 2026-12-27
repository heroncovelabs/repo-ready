"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

``profile_csv`` takes CSV text and returns a plain, JSON-serializable
:class:`dict` describing the file:

- ``dialect``: the delimiter used to parse the text (sniffed from a fixed
  candidate set unless given explicitly) and the quote character;
- ``columns``: one entry per header position, in column order, with the
  inferred type (``int``, ``float``, ``bool``, ``iso_date`` or ``string``),
  null count and rate, distinct non-null count, and min/max bounds;
- ``anomalies``: ragged rows, duplicate header names, high-null columns and
  type-drift cells, each carrying exact 1-based physical line numbers.

Only the standard :mod:`csv` module is used.  Cell values are compared after
surrounding whitespace is stripped; a cell that is empty after stripping is
null.  Blank and whitespace-only physical lines are skipped and are not data
rows; a line such as ``,,`` is a data row with null cells.

Column typing rules:

- the dominant type of a column is the most common type among its non-null
  cells; ties go to the type seen first in the column;
- when a column holds at least one ``float`` cell, ``int`` cells count as
  ``float`` (so ``1, 2.5, 3`` is a float column with no drift);
- every other non-null cell whose type differs from the dominant type is
  type drift and is reported with its line number, even in short columns
  (``1, 2, x, 3`` reports the ``x``);
- a column with no non-null cells is typed ``string``.
"""

from __future__ import annotations

import csv
import datetime as _datetime
import io
import re
from collections import Counter
from typing import Any

__all__ = ["profile_csv"]

COLUMN_TYPES: tuple[str, ...] = ("int", "float", "bool", "iso_date", "string")

_DELIMITER_CANDIDATES = (",", ";", "\t", "|")
_BOM = "\ufeff"
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_BOOL_WORDS = {"true": True, "false": False}


def _classify(value: str) -> tuple[str, Any]:
    """Return ``(type_name, typed_value)`` for a stripped non-null cell."""
    if _INT_RE.fullmatch(value):
        return "int", int(value)
    if _FLOAT_RE.fullmatch(value):
        return "float", float(value)
    lowered = value.lower()
    if lowered in _BOOL_WORDS:
        return "bool", _BOOL_WORDS[lowered]
    if _DATE_RE.fullmatch(value):
        try:
            _datetime.date.fromisoformat(value)
        except ValueError:
            return "string", value
        return "iso_date", value
    return "string", value


def _sniff_delimiter(text: str) -> str:
    """Pick the candidate delimiter giving the most consistent field counts.

    Each candidate is scored by ``(frequency of its most common field count,
    that field count)`` over all non-blank records; candidates that never
    produce more than one field score ``(0, 0)``.  Ties keep the earlier
    candidate, so the result is deterministic.  Falls back to ``","``.
    """
    best, best_score = ",", (0, 0)
    for candidate in _DELIMITER_CANDIDATES:
        reader = csv.reader(io.StringIO(text, newline=""), delimiter=candidate)
        counts = [len(row) for row in reader if row]
        if not counts:
            continue
        ranked = Counter(counts).most_common()
        top_freq = max(freq for _, freq in ranked)
        top_width = max(width for width, freq in ranked if freq == top_freq)
        score = (top_freq, top_width) if top_width > 1 else (0, 0)
        if score > best_score:
            best, best_score = candidate, score
    return best


def _records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Parse ``text`` into ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(
        io.StringIO(text, newline=""), delimiter=delimiter, quotechar='"'
    )
    records: list[tuple[int, list[str]]] = []
    previous_line = 0
    for row in reader:
        start_line = previous_line + 1
        previous_line = reader.line_num
        if row:
            records.append((start_line, row))
    return records


def _is_blank_row(fields: list[str]) -> bool:
    """True for a blank or whitespace-only physical line (not for ``,,``)."""
    return len(fields) == 1 and fields[0].strip() == ""


def _column_summary(
    index: int,
    name: str,
    cells: list[tuple[int, str | None]],
    total_rows: int,
    high_null_threshold: float,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Summarize one column.

    ``cells`` holds ``(line, stripped_value_or_None)`` for every data row.
    Returns ``(column_entry, drift_entries, high_null_entries)``.
    """
    typed: list[tuple[int, str, str, Any]] = []
    null_count = 0
    for line, value in cells:
        if value is None:
            null_count += 1
        else:
            kind, typed_value = _classify(value)
            typed.append((line, value, kind, typed_value))

    has_float = any(kind == "float" for _, _, kind, _ in typed)

    def effective(kind: str) -> str:
        return "float" if has_float and kind == "int" else kind

    counts: Counter[str] = Counter()
    first_seen: dict[str, int] = {}
    for position, (_, _, kind, _) in enumerate(typed):
        eff = effective(kind)
        counts[eff] += 1
        first_seen.setdefault(eff, position)

    if counts:
        dominant = min(
            counts, key=lambda kind: (-counts[kind], first_seen[kind])
        )
    else:
        dominant = "string"

    drift: list[dict[str, Any]] = []
    conforming: list[Any] = []
    distinct: set[str] = set()
    for line, raw, kind, typed_value in typed:
        distinct.add(raw)
        if effective(kind) == dominant:
            conforming.append(typed_value)
        else:
            drift.append(
                {
                    "line": line,
                    "column": name,
                    "index": index,
                    "value": raw,
                    "observed_type": kind,
                    "expected_type": dominant,
                }
            )

    minimum: Any = None
    maximum: Any = None
    if conforming:
        minimum = min(conforming)
        maximum = max(conforming)

    null_rate = round(null_count / total_rows, 6) if total_rows else 0.0
    entry = {
        "index": index,
        "name": name,
        "type": dominant,
        "null_count": null_count,
        "null_rate": null_rate,
        "distinct_count": len(distinct),
        "min": minimum,
        "max": maximum,
        "drift_count": len(drift),
    }
    high_null: list[dict[str, Any]] = []
    if total_rows and null_rate > high_null_threshold:
        high_null.append(
            {"column": name, "index": index, "null_rate": null_rate}
        )
    return entry, drift, high_null


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = 0.5,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report.

    ``delimiter`` overrides dialect sniffing.  A column is high-null when its
    null rate is strictly greater than ``high_null_threshold``.  The first
    non-blank record is the header; every later non-blank record is a data
    row.  A row whose field count differs from the header is ragged: missing
    cells count as nulls and surplus cells are ignored for column statistics.
    """
    if not 0.0 <= high_null_threshold <= 1.0:
        raise ValueError("high_null_threshold must be between 0 and 1")

    text = text[1:] if text.startswith(_BOM) else text
    chosen = delimiter if delimiter is not None else _sniff_delimiter(text)
    if len(chosen) != 1:
        raise ValueError("delimiter must be a single character")

    records = _records(text, chosen)
    dialect = {"delimiter": chosen, "quotechar": '"'}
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
    data = [
        (line, fields)
        for line, fields in records[1:]
        if not _is_blank_row(fields)
    ]
    total_rows = len(data)

    ragged: list[dict[str, Any]] = []
    for line, fields in data:
        if len(fields) != width:
            ragged.append(
                {"line": line, "expected": width, "actual": len(fields)}
            )

    seen: dict[str, list[int]] = {}
    for position, name in enumerate(header, start=1):
        seen.setdefault(name, []).append(position)
    duplicates = [
        {"name": name, "columns": positions, "lines": [header_line]}
        for name, positions in seen.items()
        if len(positions) > 1
    ]
    duplicates.sort(key=lambda item: item["columns"][0])

    columns: list[dict[str, Any]] = []
    drift_all: list[dict[str, Any]] = []
    high_null_all: list[dict[str, Any]] = []
    for index, name in enumerate(header):
        cells: list[tuple[int, str | None]] = []
        for line, fields in data:
            if index < len(fields):
                value = fields[index].strip()
                cells.append((line, value if value else None))
            else:
                cells.append((line, None))
        entry, drift, high_null = _column_summary(
            index + 1, name, cells, total_rows, high_null_threshold
        )
        columns.append(entry)
        drift_all.extend(drift)
        high_null_all.extend(high_null)

    return {
        "dialect": dialect,
        "row_count": total_rows,
        "column_count": width,
        "columns": columns,
        "anomalies": {
            "ragged_rows": ragged,
            "duplicate_headers": duplicates,
            "high_null_columns": high_null_all,
            "type_drift": drift_all,
        },
    }
