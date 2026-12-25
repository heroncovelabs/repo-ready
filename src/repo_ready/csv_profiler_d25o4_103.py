"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

Pure standard library (:mod:`csv`, :mod:`datetime`, :mod:`re`).  Entry point:
:func:`profile_csv`, which takes CSV text and returns a JSON-serializable
dict with:

- ``dialect``: the detected delimiter and quote character;
- ``columns``: one entry per header column, in header order, each with
  ``name``, ``type`` (``int``, ``float``, ``bool``, ``iso_date``, ``string``
  or ``empty`` when every value is blank), ``non_null``, ``nulls``,
  ``null_rate``, ``distinct``, ``min`` and ``max`` (``None`` when no bounds
  apply);
- ``anomalies``: a list of dicts with ``kind``, ``line`` (1-based physical
  line number of the row, the header being line 1) and ``detail``.

Anomaly kinds:

- ``ragged_row``: the row has a different number of fields than the header;
- ``duplicate_header``: a header name occurs more than once (reported once
  per extra occurrence, on the header line);
- ``high_null_column``: the null rate of a column is at or above
  ``null_threshold``;
- ``type_drift``: a non-null value does not fit the majority type of its
  column (e.g. text in an otherwise integer column).  Column type is the
  most frequent cell type (ties go to the narrower type); int cells count
  as float in a column that has floats.  Drift rows are reported on their
  physical line.

Null values are empty or whitespace-only cells.  Type inference order is
bool, int, float, iso_date, string; ``true``/``false`` (any case) are bool,
``0``/``1`` are int (so a column of 0/1 is int, not bool).
"""

from __future__ import annotations

import csv
import io
import re
from collections import Counter
from datetime import date

__all__ = ["ANOMALY_KINDS", "TYPES", "profile_csv"]

#: Anomaly kinds the profiler can report.
ANOMALY_KINDS = ("ragged_row", "duplicate_header", "high_null_column", "type_drift")

#: Column types, from narrowest to widest.
TYPES = ("bool", "int", "float", "iso_date", "string")

_BOOL_WORDS = frozenset({"true", "false"})
_INT_RE = re.compile(r"[+-]?\d+\Z")
_FLOAT_RE = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?\Z")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}\Z")
_WIDER = {"bool": 1, "int": 2, "float": 3, "iso_date": 4, "string": 5}


def _cell_type(value: str) -> str:
    """Return the narrowest type name that accepts a non-null cell value."""
    if value.lower() in _BOOL_WORDS:
        return "bool"
    if _INT_RE.match(value):
        return "int"
    if _FLOAT_RE.match(value):
        return "float"
    if _DATE_RE.match(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"




def _compatible(cell: str, column: str) -> bool:
    """Return True when a non-null cell fits the column's majority type."""
    if column == "string":
        return True
    if column == "float":
        return cell in ("int", "float")
    return cell == column


def _detect_dialect(text: str) -> dict[str, str]:
    """Sniff the delimiter and quote character; fall back to comma/double quote."""
    default = {"delimiter": ",", "quotechar": '"'}
    sample = text[:65536]
    if not sample.strip():
        return default
    try:
        found = csv.Sniffer().sniff(sample, delimiters=",;\t|")
    except csv.Error:
        return default
    return {"delimiter": found.delimiter, "quotechar": found.quotechar or '"'}


def _records(text: str, dialect: dict[str, str]) -> tuple[list[str], list[tuple[int, list[str]]]]:
    """Return ``(header, [(line, row), ...])``; blank lines are skipped.

    ``line`` is the 1-based physical line on which the record starts, so
    quoted fields spanning several lines still report the correct line.
    """
    reader = csv.reader(
        io.StringIO(text, newline=""),
        delimiter=dialect["delimiter"],
        quotechar=dialect["quotechar"],
        strict=False,
    )
    try:
        header = next(reader)
    except StopIteration:
        return [], []
    rows: list[tuple[int, list[str]]] = []
    while True:
        start = reader.line_num + 1
        try:
            row = next(reader)
        except StopIteration:
            break
        if row:
            rows.append((start, row))
    return header, rows


def _numeric(value: str) -> int | float:
    if _INT_RE.match(value):
        return int(value)
    return float(value)


def _bounds(column: str, values: list[str]) -> tuple[object, object]:
    """Return ``(min, max)`` of the non-null values for a column type."""
    if not values or column == "bool":
        return None, None
    if column in ("int", "float"):
        numbers = [_numeric(v) for v in values]
        return min(numbers), max(numbers)
    # ISO dates in fixed YYYY-MM-DD form, and strings, sort correctly as text.
    return min(values), max(values)


def _column_report(name: str, cells: list[str | None], rows_total: int) -> tuple[dict, list[int]]:
    """Build the report for one column; returns ``(report, drift_indexes)``.

    ``cells`` holds the stripped value per profiled row, ``None`` for nulls.
    Drift indexes are positions in ``cells`` whose type does not fit the
    majority type of the column.
    """
    present = [(i, c) for i, c in enumerate(cells) if c is not None]
    types = [(i, _cell_type(c)) for i, c in present]
    counts = Counter(t for _, t in types)
    if counts:
        # Majority type; ties go to the narrower type in TYPES order.
        majority = max(TYPES, key=lambda t: (counts.get(t, 0), -TYPES.index(t)))
        if majority == "int" and counts.get("float"):
            majority = "float"
    else:
        majority = "empty"
    drift = [i for i, t in types if not _compatible(t, majority)]
    drift_set = set(drift)
    values = [c for i, c in present if i not in drift_set]
    low, high = _bounds(majority, values)
    nulls = rows_total - len(present)
    report = {
        "name": name,
        "type": majority,
        "non_null": len(present),
        "nulls": nulls,
        "null_rate": round(nulls / rows_total, 6) if rows_total else 0.0,
        "distinct": len({c for _, c in present}),
        "min": low,
        "max": high,
    }
    return report, drift


def profile_csv(text: str, *, null_threshold: float = 0.5) -> dict:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report.

    ``null_threshold`` (0 to 1 inclusive) is the null rate at or above which a
    column is reported as ``high_null_column``.  Raises :class:`TypeError` when
    ``text`` is not a string and :class:`ValueError` when the threshold is out
    of range.  Empty input yields no columns and no anomalies.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    if isinstance(null_threshold, bool) or not isinstance(null_threshold, (int, float)):
        raise TypeError("null_threshold must be a number")
    if not 0 <= null_threshold <= 1:
        raise ValueError(f"null_threshold must be within [0, 1], got {null_threshold!r}")

    dialect = _detect_dialect(text)
    header, records = _records(text, dialect)
    anomalies: list[dict] = []
    if not header:
        return {"dialect": dialect, "columns": [], "anomalies": []}

    seen: Counter[str] = Counter()
    for name in header:
        seen[name] += 1
        if seen[name] > 1:
            anomalies.append({
                "kind": "duplicate_header",
                "line": 1,
                "detail": f"header name {name!r} occurs {seen[name]} times",
            })

    width = len(header)
    good: list[tuple[int, list[str]]] = []
    for line, row in records:
        if len(row) != width:
            anomalies.append({
                "kind": "ragged_row",
                "line": line,
                "detail": f"expected {width} fields, got {len(row)}",
            })
        else:
            good.append((line, row))

    rows_total = len(good)
    columns: list[dict] = []
    for col, name in enumerate(header):
        raw = [row[col].strip() for _, row in good]
        cells: list[str | None] = [v if v else None for v in raw]
        report, drift = _column_report(name, cells, rows_total)
        columns.append(report)
        if report["null_rate"] >= null_threshold and rows_total:
            anomalies.append({
                "kind": "high_null_column",
                "line": 1,
                "detail": f"column {name!r} null rate {report['null_rate']}",
            })
        for idx in drift:
            anomalies.append({
                "kind": "type_drift",
                "line": good[idx][0],
                "detail": f"column {name!r} value {raw[idx]!r} does not fit type {report['type']}",
            })

    anomalies.sort(key=lambda a: (a["line"], ANOMALY_KINDS.index(a["kind"])))
    return {"dialect": dialect, "columns": columns, "anomalies": anomalies}
