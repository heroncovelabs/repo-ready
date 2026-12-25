"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

Pure standard library (:mod:`csv`, :mod:`datetime`, :mod:`re`).  The entry
point :func:`profile_csv` takes CSV *text* and returns a JSON-serializable
dict with:

- ``dialect``: delimiter, quotechar and line terminator detected by
  :func:`sniff_dialect` (falls back to ``","`` / ``'"'`` when undecidable);
- ``columns``: one entry per header column, in header order, each with
  ``name``, ``index``, ``type`` (``int``, ``float``, ``bool``, ``iso_date``,
  ``string``), ``null_count``, ``null_rate``, ``distinct_count``, and
  ``min``/``max`` bounds (numeric for int/float, ISO strings for dates,
  lexicographic for strings, ``None`` for bool or when there are no values);
- ``anomalies``: a list sorted by ``(line, kind, column)`` of dicts with
  ``kind``, ``line`` (1-based physical line of the record), and details.

Anomaly kinds:

- ``ragged_row``: a data row whose field count differs from the header;
- ``duplicate_header``: a header name that occurs more than once (reported
  once per extra occurrence, on the header line 1);
- ``high_null_column``: a column whose null rate is ``>= high_null_threshold``;
- ``type_drift``: a non-empty value that does not match the type inferred for
  its column (the column type is the most specific type that fits every
  non-null value, so a drift row is one whose value breaks the dominant type).

Empty cells are nulls.  Column type inference is done over non-null values:
``bool`` accepts only ``true``/``false`` (case-insensitive), ``int`` accepts
optionally signed decimal digits, ``float`` accepts any value ``float()``
parses that is finite, ``iso_date`` requires ``YYYY-MM-DD`` that is a real
date.  A column with no non-null values is typed ``string``.
"""

from __future__ import annotations

import csv
import io
import math
import re
from collections import Counter
from datetime import date

__all__ = [
    "COLUMN_TYPES",
    "DEFAULT_HIGH_NULL_THRESHOLD",
    "profile_csv",
    "sniff_dialect",
]

#: Column types from most to least specific (``string`` is the fallback).
COLUMN_TYPES = ("bool", "int", "float", "iso_date", "string")

DEFAULT_HIGH_NULL_THRESHOLD = 0.5

_INT_RE = re.compile(r"[+-]?[0-9]+\Z")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}\Z")
_BOOL_VALUES = ("true", "false")
_DELIMITERS = (",", ";", "\t", "|")


def sniff_dialect(text: str) -> dict[str, str]:
    """Return the delimiter, quotechar and line terminator of ``text``.

    The delimiter is chosen among ``,;|<tab>`` as the candidate that yields
    the same, non-zero field count on the most non-empty lines of the first
    sample; ties prefer the order above.  Falls back to ``","`` when no
    candidate is consistent.  Raises :class:`TypeError` for non-str input.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    lines = [line for line in text.splitlines() if line.strip()][:50]
    delimiter = ","
    best = -1
    for candidate in _DELIMITERS:
        counts = [len(next(csv.reader([line], delimiter=candidate))) for line in lines]
        if not counts or counts[0] < 2:
            continue
        consistent = sum(1 for c in counts if c == counts[0])
        if consistent > best:
            best = consistent
            delimiter = candidate
    terminator = "\r\n" if "\r\n" in text else ("\n" if "\n" in text else "\n")
    return {"delimiter": delimiter, "quotechar": '"', "line_terminator": terminator}


def _classify(value: str) -> str:
    """Return the most specific kind of one non-null, stripped value."""
    if value.lower() in _BOOL_VALUES:
        return "bool"
    if _INT_RE.match(value):
        return "int"
    if _is_float(value):
        return "float"
    if _is_iso_date(value):
        return "iso_date"
    return "string"


def _is_float(value: str) -> bool:
    try:
        return math.isfinite(float(value))
    except ValueError:
        return False


def _is_iso_date(value: str) -> bool:
    if not _DATE_RE.match(value):
        return False
    try:
        date.fromisoformat(value)
    except ValueError:
        return False
    return True


def _fits(value: str, kind: str) -> bool:
    """Return True when a non-null stripped value belongs to column ``kind``."""
    if kind == "string":
        return True
    if kind == "bool":
        return value.lower() in _BOOL_VALUES
    if kind == "int":
        return bool(_INT_RE.match(value))
    if kind == "float":
        return _is_float(value)
    if kind == "iso_date":
        return _is_iso_date(value)
    return False


def _column_type(values: list[str]) -> str:
    """Choose the dominant type of a column from its non-null stripped values.

    Numeric kinds are folded: ``int`` and ``float`` count together as
    numeric, and the column is ``int`` only when every numeric value is an
    integer.  Ties go to the order bool, numeric, iso_date, string.
    """
    if not values:
        return "string"
    kinds = Counter(_classify(v) for v in values)
    numeric = kinds["int"] + kinds["float"]
    order = ("bool", "numeric", "iso_date", "string")
    groups = {"bool": kinds["bool"], "numeric": numeric, "iso_date": kinds["iso_date"], "string": kinds["string"]}
    best = max(order, key=lambda g: (groups[g], -order.index(g)))
    if best == "numeric":
        return "float" if kinds["float"] else "int"
    return best


def _bounds(values: list[str], kind: str) -> tuple[object, object]:
    if not values or kind == "bool":
        return None, None
    if kind == "int":
        numbers = [int(v) for v in values]
        return min(numbers), max(numbers)
    if kind == "float":
        numbers = [float(v) for v in values]
        return min(numbers), max(numbers)
    return min(values), max(values)


def _validate_threshold(threshold: float) -> float:
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise TypeError("high_null_threshold must be a number")
    if not 0 <= threshold <= 1 or math.isnan(threshold):
        raise ValueError("high_null_threshold must be between 0 and 1")
    return float(threshold)


def profile_csv(
    text: str, *, high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD
) -> dict[str, object]:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report.

    The first record is the header.  Ragged data rows are padded with nulls
    (missing cells) and their extra cells are ignored for statistics.  Blank
    lines are skipped.  Raises :class:`TypeError` for non-str text and
    :class:`ValueError` when ``high_null_threshold`` is outside ``[0, 1]``.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    threshold = _validate_threshold(high_null_threshold)
    dialect = sniff_dialect(text)
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=dialect["delimiter"])

    records: list[tuple[int, list[str]]] = []
    while True:
        start = reader.line_num + 1
        try:
            row = next(reader)
        except StopIteration:
            break
        if row:
            records.append((start, row))

    if not records:
        return {"dialect": dialect, "header_line": None, "data_rows": 0, "columns": [], "anomalies": []}

    header_line, header = records[0]
    names = [name.strip() for name in header]
    width = len(names)
    data = records[1:]
    anomalies: list[dict[str, object]] = []

    seen: Counter[str] = Counter()
    for name in names:
        seen[name] += 1
    occurrence: Counter[str] = Counter()
    for index, name in enumerate(names):
        occurrence[name] += 1
        if occurrence[name] > 1:
            anomalies.append({
                "kind": "duplicate_header",
                "line": header_line,
                "column": name,
                "index": index,
                "detail": f"header name {name!r} occurs {seen[name]} times",
            })

    cells: list[list[str]] = [[] for _ in range(width)]
    for line, row in data:
        if len(row) != width:
            anomalies.append({
                "kind": "ragged_row",
                "line": line,
                "column": None,
                "index": None,
                "detail": f"expected {width} fields, found {len(row)}",
            })
        for index in range(width):
            cells[index].append(row[index].strip() if index < len(row) else "")

    row_count = len(data)
    columns: list[dict[str, object]] = []
    for index, name in enumerate(names):
        raw = cells[index]
        # Each cell is paired with its physical line so drift can be located.
        lines = [line for line, _ in data]
        present = [(lines[i], raw[i]) for i in range(row_count) if raw[i] != ""]
        values = [v for _, v in present]
        null_count = row_count - len(present)
        null_rate = round(null_count / row_count, 6) if row_count else 0.0
        kind = _column_type(values)
        if kind != "string":
            for line, value in present:
                if not _fits(value, kind):
                    anomalies.append({
                        "kind": "type_drift",
                        "line": line,
                        "column": name,
                        "index": index,
                        "detail": f"value {value!r} is not {kind}",
                    })
        fitting = [v for v in values if _fits(v, kind)]
        low, high = _bounds(fitting if kind != "string" else values, kind)
        if row_count and null_rate >= threshold:
            anomalies.append({
                "kind": "high_null_column",
                "line": header_line,
                "column": name,
                "index": index,
                "detail": f"null rate {null_rate} >= {threshold}",
            })
        columns.append({
            "name": name,
            "index": index,
            "type": kind,
            "null_count": null_count,
            "null_rate": null_rate,
            "distinct_count": len(set(values)),
            "min": low,
            "max": high,
        })

    anomalies.sort(key=lambda a: (a["line"], a["kind"], a["column"] or "", a["index"] or 0))
    return {
        "dialect": dialect,
        "header_line": header_line,
        "data_rows": row_count,
        "columns": columns,
        "anomalies": anomalies,
    }
