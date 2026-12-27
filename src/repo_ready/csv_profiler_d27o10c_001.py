"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

The input is CSV *text*; parsing is done with the :mod:`csv` module of the
standard library only.  The result is a plain ``dict`` that is
JSON-serializable and identical for identical input.

Dialect
    The field delimiter is chosen from ``, ; TAB |``.  The candidate whose
    records most often share one field count (greater than one) wins; ties go
    to the candidate listed first.  ``delimiter`` may be passed to override
    detection.  The first non-blank record is the header.

Column typing
    Every non-null cell is classified as ``bool`` (``true``/``false``, any
    case), ``int``, ``float`` (finite), ``iso_date`` (``YYYY-MM-DD`` that is a
    real calendar date) or ``string``.  A cell is null when it is empty or
    whitespace-only; cells missing from a short row are null too.  The
    column type is the most common kind among the non-null cells, where an
    ``int`` counts as ``float`` once the column holds a float.  Ties are broken
    in the order ``int``, ``float``, ``bool``, ``iso_date``, ``string``.  A
    column with no non-null cells has type ``None``.

Anomalies
    * ``ragged_rows``: data records whose field count differs from the header.
    * ``duplicate_headers``: header names that occur more than once.
    * ``high_null_columns``: columns whose null rate is above a threshold.
    * ``type_drift``: every non-null cell whose kind differs from its column's
      type.  There is no minimum share or row count: a single stray value in a
      short column is drift.

Line numbers are 1-based physical line numbers in the input text, so a quoted
field spanning several lines is reported at the line where its record starts.
Blank lines are skipped and are not records.
"""

from __future__ import annotations

import csv
import io
import math
import re
from collections import Counter
from datetime import date

__all__ = ["DELIMITER_CANDIDATES", "KIND_PRIORITY", "profile_csv"]

DELIMITER_CANDIDATES = (",", ";", "\t", "|")

# Tie-break order for column types (earlier wins on equal counts).
KIND_PRIORITY = ("int", "float", "bool", "iso_date", "string")

_INT_RE = re.compile(r"[+-]?[0-9]+", re.ASCII)
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", re.ASCII)
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", re.ASCII)

DEFAULT_HIGH_NULL_THRESHOLD = 0.5


def _classify(cell: str) -> str | None:
    """Return the kind of one cell, or ``None`` when the cell is null."""
    value = cell.strip()
    if not value:
        return None
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value):
        if math.isfinite(float(value)):
            return "float"
        return "string"
    if value.lower() in ("true", "false"):
        return "bool"
    if _DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _is_blank(record: list[str]) -> bool:
    return not record or (len(record) == 1 and not record[0].strip())


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, quotechar='"')
    records: list[tuple[int, list[str]]] = []
    while True:
        before = reader.line_num
        try:
            fields = next(reader)
        except StopIteration:
            break
        if _is_blank(fields):
            continue
        records.append((before + 1, fields))
    return records


def _detect_delimiter(text: str) -> str:
    """Pick the candidate delimiter whose field counts are most consistent."""
    best = ","
    best_score = 0
    for candidate in DELIMITER_CANDIDATES:
        try:
            records = _read_records(text, candidate)
        except csv.Error:
            continue
        counts = Counter(len(fields) for _, fields in records if len(fields) > 1)
        if not counts:
            continue
        score = max(counts.values())
        if score > best_score:
            best, best_score = candidate, score
    return best


def _validate_threshold(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("high_null_threshold must be a number")
    if not 0.0 <= value <= 1.0:
        raise ValueError("high_null_threshold must be within [0, 1]")
    return float(value)


def _profile_column(
    index: int,
    name: str,
    cells: list[tuple[int, str]],
    row_count: int,
) -> tuple[dict, list[dict]]:
    """Profile one column.

    ``cells`` holds ``(line, raw_value)`` for every data row that has this
    column.  Returns the column summary and its type-drift records.
    """
    kinds: list[tuple[int, str, str, str]] = []  # (line, raw, stripped, kind)
    for line, raw in cells:
        kind = _classify(raw)
        if kind is not None:
            kinds.append((line, raw, raw.strip(), kind))

    counts: Counter[str] = Counter(entry[3] for entry in kinds)
    if counts.get("float"):
        counts["float"] += counts.pop("int", 0)

    dominant: str | None = None
    best = 0
    for kind in KIND_PRIORITY:
        if counts.get(kind, 0) > best:
            dominant, best = kind, counts[kind]

    def conforms(kind: str) -> bool:
        return kind == dominant or (dominant == "float" and kind == "int")

    drift: list[dict] = []
    conforming: list[tuple[str, str]] = []  # (kind, stripped)
    for line, raw, stripped, kind in kinds:
        if conforms(kind):
            conforming.append((kind, stripped))
        else:
            drift.append(
                {
                    "line": line,
                    "column": name,
                    "column_index": index + 1,
                    "value": raw,
                    "expected": dominant,
                    "found": kind,
                }
            )

    non_null = len(kinds)
    null_count = row_count - non_null
    minimum: object = None
    maximum: object = None
    if dominant in ("int", "float"):
        numbers = [int(s) if k == "int" else float(s) for k, s in conforming]
        if numbers:
            if dominant == "float":
                numbers = [float(n) for n in numbers]
            minimum, maximum = min(numbers), max(numbers)
    elif dominant in ("iso_date", "string"):
        values = [s for _, s in conforming]
        if values:
            minimum, maximum = min(values), max(values)

    summary = {
        "index": index + 1,
        "name": name,
        "type": dominant,
        "non_null_count": non_null,
        "null_count": null_count,
        "null_rate": null_count / row_count if row_count else 0.0,
        "distinct_count": len({stripped for _, _, stripped, _ in kinds}),
        "min": minimum,
        "max": maximum,
        "drift_count": len(drift),
    }
    return summary, drift


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict:
    """Profile CSV ``text`` and return a JSON-serializable report.

    ``delimiter`` overrides dialect detection when given.  A column is
    ``high_null`` when its null rate is strictly greater than
    ``high_null_threshold``.
    """
    threshold = _validate_threshold(high_null_threshold)
    if not isinstance(text, str):
        raise TypeError("text must be str")
    if delimiter is None:
        delimiter = _detect_delimiter(text)
    elif len(delimiter) != 1:
        raise ValueError("delimiter must be a single character")

    records = _read_records(text, delimiter)
    if not records:
        header_line, header = None, []
        data: list[tuple[int, list[str]]] = []
    else:
        header_line, header = records[0]
        data = records[1:]

    row_count = len(data)
    ragged = [
        {"line": line, "expected": len(header), "actual": len(fields)}
        for line, fields in data
        if len(fields) != len(header)
    ]

    columns: list[dict] = []
    drift: list[dict] = []
    for i, name in enumerate(header):
        cells = [(line, fields[i]) for line, fields in data if i < len(fields)]
        summary, column_drift = _profile_column(i, name, cells, row_count)
        columns.append(summary)
        drift.extend(column_drift)

    positions: dict[str, list[int]] = {}
    for i, name in enumerate(header):
        positions.setdefault(name, []).append(i + 1)
    duplicates = [
        {"name": name, "columns": idxs}
        for name, idxs in positions.items()
        if len(idxs) > 1
    ]

    high_null = [
        {"name": c["name"], "index": c["index"], "null_rate": c["null_rate"]}
        for c in columns
        if row_count and c["null_rate"] > threshold
    ]

    drift.sort(key=lambda d: (d["line"], d["column_index"]))
    return {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header_line": header_line,
        "row_count": row_count,
        "column_count": len(header),
        "columns": columns,
        "anomalies": {
            "ragged_rows": ragged,
            "duplicate_headers": duplicates,
            "high_null_columns": high_null,
            "type_drift": drift,
        },
    }
