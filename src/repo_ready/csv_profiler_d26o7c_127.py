"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

Pure standard library (:mod:`csv`, :mod:`datetime`, :mod:`re`).  The entry
point :func:`profile_csv` takes CSV text and returns a JSON-serializable
dict with:

- ``dialect``: the detected delimiter, quote character and line terminator
  style (a deterministic sniff over the first lines);
- ``columns``: one entry per header column, in header order, with the
  inferred ``type`` (``int``, ``float``, ``bool``, ``iso_date``, ``string``
  or ``empty`` when the column holds no non-null values), ``null_count``,
  ``null_rate``, ``distinct_count`` and ``min``/``max`` bounds (numeric
  bounds for numeric columns, ISO strings for date columns, lexical bounds
  for string columns, ``None`` otherwise);
- ``anomalies``: a list of dicts with ``kind``, ``line`` (1-based physical
  line number of the CSV record) and ``detail``.  Kinds are
  ``ragged_row``, ``duplicate_header``, ``high_null_column`` (line is
  ``None``, since it concerns the whole column) and ``type_drift`` (a value
  that does not match the type of its column).

Line numbers are the 1-based physical line on which the record starts.
Empty cells are nulls.  Column types are decided over the non-null values:
``bool`` only for ``true``/``false`` (case-insensitive), ``int``/``float``
for numbers, ``iso_date`` for ``YYYY-MM-DD`` dates that exist in the
calendar, otherwise ``string``.  When a column mixes types the dominant
type (ties broken by the order above) is used and the other values are
reported as ``type_drift``.
"""

from __future__ import annotations

import csv
import io
import re
from collections import Counter
from collections.abc import Iterable
from datetime import date

__all__ = [
    "DEFAULT_HIGH_NULL_THRESHOLD",
    "profile_csv",
]

#: A column whose null rate is strictly greater than this is high-null.
DEFAULT_HIGH_NULL_THRESHOLD = 0.5

_TYPE_ORDER = ("bool", "int", "float", "iso_date", "string")
_BOOL_VALUES = {"true", "false"}
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?")
_DATE_RE = re.compile(r"(\d{4})-(\d{2})-(\d{2})")


def _classify(value: str) -> str:
    """Return the narrowest type name for one non-null cell value."""
    if value.lower() in _BOOL_VALUES:
        return "bool"
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value):
        return "float"
    match = _DATE_RE.fullmatch(value)
    if match:
        try:
            date(*(int(part) for part in match.groups()))
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _sniff_dialect(text: str) -> dict[str, object]:
    """Deterministically pick the delimiter among ``,;\\t|`` from the text."""
    lines = [line for line in text.splitlines() if line.strip()][:20]
    candidates = [",", ";", "\t", "|"]
    best = ","
    best_score = -1
    for delimiter in candidates:
        counts = [line.count(delimiter) for line in lines]
        if not counts or counts[0] == 0:
            continue
        # A good delimiter occurs the same number of times on every line.
        consistent = sum(1 for c in counts if c == counts[0])
        score = consistent * 1000 + counts[0]
        if score > best_score:
            best, best_score = delimiter, score
    line_terminator = "\r\n" if "\r\n" in text else ("\n" if "\n" in text else "")
    delimiter_names = {",": "comma", ";": "semicolon", "\t": "tab", "|": "pipe"}
    return {
        "delimiter": best,
        "delimiter_name": delimiter_names[best],
        "quotechar": '"',
        "line_terminator": {"\r\n": "crlf", "\n": "lf", "": "none"}[line_terminator],
    }


def _column_stats(
    name: str, cells: list[tuple[int, str]], threshold: float
) -> tuple[dict[str, object], list[dict]]:
    """Build the profile entry for one column plus its type-drift anomalies.

    ``cells`` holds ``(line, value)`` for every well-formed data record.
    ``int`` and ``float`` values are compatible: a numeric column holding
    both is typed ``float`` without drift.
    """
    total = len(cells)
    non_null = [(line, value) for line, value in cells if value.strip() != ""]
    nulls = total - len(non_null)
    null_rate = round(nulls / total, 6) if total else 0.0
    classes = [(line, value, _classify(value.strip())) for line, value in non_null]
    counts = Counter(cls for _, _, cls in classes)
    if not counts:
        dominant = "empty"
    else:
        dominant = min(counts, key=lambda c: (-counts[c], _TYPE_ORDER.index(c)))
        if dominant == "int" and "float" in counts:
            dominant = "float"
    numeric = dominant in ("int", "float")

    def matches(cls: str) -> bool:
        return cls == dominant or (numeric and cls in ("int", "float"))

    anomalies: list[dict] = []
    typed: list[str] = []
    for line, value, cls in classes:
        if matches(cls):
            typed.append(value.strip())
        else:
            anomalies.append(
                {
                    "kind": "type_drift",
                    "line": line,
                    "detail": f"column {name!r} expected {dominant}, got {cls} value {value!r}",
                }
            )

    lower: object = None
    upper: object = None
    if dominant == "int" and typed:
        # Exact integer bounds; never routed through float.
        ints = [int(v) for v in typed]
        lower, upper = min(ints), max(ints)
    elif dominant == "float" and typed:
        numbers = [float(v) for v in typed]
        lower, upper = min(numbers), max(numbers)
    elif dominant in ("iso_date", "string") and typed:
        lower, upper = min(typed), max(typed)

    if total and null_rate > threshold:
        anomalies.append(
            {
                "kind": "high_null_column",
                "line": None,
                "detail": f"column {name!r} null rate {null_rate} exceeds {threshold}",
            }
        )

    entry = {
        "name": name,
        "type": dominant,
        "null_count": nulls,
        "null_rate": null_rate,
        "distinct_count": len({value for _, value in non_null}),
        "min": lower,
        "max": upper,
    }
    return entry, anomalies


def _check_headers(header: list[str]) -> list[dict]:
    """Report every header name that repeats an earlier one (1-based line 1)."""
    seen: dict[str, int] = {}
    anomalies = []
    for index, raw in enumerate(header, start=1):
        key = raw.strip()
        if key in seen:
            anomalies.append(
                {
                    "kind": "duplicate_header",
                    "line": 1,
                    "detail": f"column {index} repeats header {key!r} first seen in column {seen[key]}",
                }
            )
        else:
            seen[key] = index
    return anomalies


def _validate_threshold(threshold: float) -> float:
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise TypeError("high_null_threshold must be a number")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("high_null_threshold must be between 0 and 1")
    return float(threshold)


def profile_csv(
    text: str,
    *,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, object]:
    """Profile CSV ``text`` (first line is the header) and return a report.

    Raises :class:`TypeError` when ``text`` is not a string or the threshold
    is not a number, and :class:`ValueError` when the threshold is outside
    ``[0, 1]``.  Empty text (or text with no header record) yields an empty
    report with no columns.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    threshold = _validate_threshold(high_null_threshold)
    dialect = _sniff_dialect(text)
    reader = csv.reader(
        io.StringIO(text, newline=""),
        delimiter=str(dialect["delimiter"]),
        quotechar='"',
        strict=False,
    )
    records: list[tuple[int, list[str]]] = []
    while True:
        start = reader.line_num + 1
        try:
            row = next(reader)
        except StopIteration:
            break
        records.append((start, row))
    if not records:
        return {
            "dialect": dialect,
            "row_count": 0,
            "column_count": 0,
            "columns": [],
            "anomalies": [],
        }
    header = [cell.strip() for cell in records[0][1]]
    anomalies = _check_headers(header)
    body = [(line, row) for line, row in records[1:] if row]
    well_formed = []
    for line, row in body:
        if len(row) == len(header):
            well_formed.append((line, row))
        else:
            anomalies.append(
                {
                    "kind": "ragged_row",
                    "line": line,
                    "detail": f"expected {len(header)} fields, got {len(row)}",
                }
            )
    columns = []
    for index, name in enumerate(header):
        cells = [(line, row[index]) for line, row in well_formed]
        entry, column_anomalies = _column_stats(name, cells, threshold)
        columns.append(entry)
        anomalies.extend(column_anomalies)
    anomalies.sort(key=lambda a: (a["line"] is None, a["line"] or 0, a["kind"], a["detail"]))
    return {
        "dialect": dialect,
        "row_count": len(well_formed),
        "column_count": len(header),
        "columns": columns,
        "anomalies": anomalies,
    }
