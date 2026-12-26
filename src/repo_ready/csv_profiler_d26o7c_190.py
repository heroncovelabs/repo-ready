"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

Pure standard library (:mod:`csv`, :mod:`datetime`, :mod:`re`).  The public
entry point is :func:`profile_csv_text`, which takes CSV text and returns a
JSON-serializable dict with:

- ``dialect``: the delimiter, quote character and line terminator style that
  were used (sniffed from a fixed candidate set, so the result is stable);
- ``columns``: one entry per header column, in header order, with the inferred
  ``type`` (``int``, ``float``, ``bool``, ``iso_date`` or ``string``), the
  ``null_count``/``null_rate``, ``distinct_count`` and ``min``/``max`` bounds
  over the non-null values;
- ``anomalies``: ragged rows, duplicate header names, high-null columns and
  type-drift rows, each carrying an exact 1-based physical line number.

Line numbers count physical lines of the input text (the header is line 1),
so a quoted field spanning several lines still reports the line on which the
record starts.
"""

from __future__ import annotations

import csv
import io
import re
from collections.abc import Iterable
from datetime import date

__all__ = [
    "COLUMN_TYPES",
    "HIGH_NULL_THRESHOLD",
    "profile_csv_text",
]

#: Column types from most to least specific (``string`` is the fallback).
COLUMN_TYPES = ("int", "float", "bool", "iso_date", "string")

#: A column whose null rate is strictly greater than this is flagged.
HIGH_NULL_THRESHOLD = 0.5

#: Cells that count as missing values.
NULL_TOKENS = frozenset({"", "null", "na", "n/a", "none"})

_CANDIDATE_DELIMITERS = (",", ";", "\t", "|")
_BOOL_TOKENS = frozenset({"true", "false", "yes", "no", "0", "1", "t", "f", "y", "n"})
_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _is_null(cell: str) -> bool:
    return cell.strip().lower() in NULL_TOKENS


def _is_int(cell: str) -> bool:
    return bool(_INT_RE.match(cell))


def _is_float(cell: str) -> bool:
    return bool(_FLOAT_RE.match(cell))


def _is_bool(cell: str) -> bool:
    return cell.lower() in _BOOL_TOKENS


def _is_iso_date(cell: str) -> bool:
    if not _ISO_DATE_RE.match(cell):
        return False
    try:
        date.fromisoformat(cell)
    except ValueError:
        return False
    return True


#: Checks from most to least specific; ``string`` accepts anything.
_TYPE_CHECKS = (
    ("int", _is_int),
    ("float", _is_float),
    ("bool", _is_bool),
    ("iso_date", _is_iso_date),
)


def _classify(cell: str) -> str:
    """Return the most specific type name that ``cell`` (non-null) matches."""
    for name, check in _TYPE_CHECKS:
        if check(cell):
            return name
    return "string"


def _sniff_delimiter(text: str) -> str:
    """Pick the candidate delimiter that splits the first lines most evenly.

    A delimiter is preferred when every non-empty sampled line yields the same
    number of fields greater than one; ties go to the candidate order above.
    Falls back to ``,`` when no candidate splits the sample.
    """
    sample = [line for line in text.splitlines()[:20] if line.strip()]
    best, best_score = ",", 0
    for candidate in _CANDIDATE_DELIMITERS:
        counts = {len(row) for row in csv.reader(sample, delimiter=candidate)}
        if len(counts) == 1:
            width = counts.pop()
            if width > 1 and width > best_score:
                best, best_score = candidate, width
    return best


def _line_terminator(text: str) -> str:
    if "\r\n" in text:
        return "\r\n"
    if "\n" in text:
        return "\n"
    if "\r" in text:
        return "\r"
    return ""


def _detect_dialect(text: str) -> dict[str, object]:
    """Describe the dialect used by ``text``; quote char is always ``"``."""
    return {
        "delimiter": _sniff_delimiter(text),
        "quotechar": '"',
        "line_terminator": _line_terminator(text),
    }


def _parse_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` per non-blank record.

    ``start_line`` is the 1-based physical line on which the record starts;
    the reader's ``line_num`` tells where each record ends, so multi-line
    quoted fields do not shift later line numbers.  Blank lines are skipped.
    """
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records: list[tuple[int, list[str]]] = []
    start = 1
    for fields in reader:
        if fields:
            records.append((start, fields))
        start = reader.line_num + 1
    return records


def _dominant_class(classes: list[str]) -> str | None:
    """Most frequent non-string class; ties go to the more general order."""
    counts = {name: classes.count(name) for name in set(classes) if name != "string"}
    if not counts:
        return None
    best = max(counts.values())
    for name in COLUMN_TYPES:
        if counts.get(name) == best:
            return name
    return None


def _drifts(expected: str, actual: str) -> bool:
    """A cell drifts when its class does not fit the dominant class.

    An ``int`` cell fits a ``float`` column; every other mismatch is drift.
    """
    if expected == actual:
        return False
    return not (expected == "float" and actual == "int")


def _column_type(values: list[str]) -> str:
    """Strictest type that every non-null value fits, else ``string``."""
    if not values:
        return "string"
    for name, check in _TYPE_CHECKS:
        if all(check(v) for v in values):
            return name
    return "string"


def _bounds(values: list[str], kind: str) -> tuple[object, object]:
    """Min and max of non-null values as JSON-friendly scalars."""
    if not values or kind == "bool":
        return None, None
    if kind == "int":
        nums = [int(v) for v in values]
        return min(nums), max(nums)
    if kind == "float":
        nums = [float(v) for v in values]
        return min(nums), max(nums)
    if kind == "iso_date":
        return min(values), max(values)
    return min(values), max(values)


def _profile_columns(
    header: list[str], rows: list[tuple[int, list[str]]]
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Build per-column profiles and type-drift anomalies.

    ``rows`` holds only well-formed records (matching header width).  Drift is
    judged per column: when the strict type is ``string`` but most non-null
    cells share a dominant non-string class, the cells off that class are
    reported with their exact line numbers.
    """
    columns: list[dict[str, object]] = []
    drift: list[dict[str, object]] = []
    total = len(rows)
    for index, name in enumerate(header):
        cells = [fields[index] for _, fields in rows]
        values = [c for c in cells if not _is_null(c)]
        nulls = total - len(values)
        kind = _column_type(values)
        low, high = _bounds(values, kind)
        columns.append(
            {
                "name": name,
                "index": index,
                "type": kind,
                "null_count": nulls,
                "null_rate": round(nulls / total, 4) if total else 0.0,
                "distinct_count": len({c.strip() for c in values}),
                "min": low,
                "max": high,
            }
        )
        if kind != "string" or not values:
            continue
        classes = [(line, _classify(c)) for (line, _), c in zip(rows, cells) if not _is_null(c)]
        dominant = _dominant_class([cls for _, cls in classes])
        if dominant is None:
            continue
        for line, cls in classes:
            if _drifts(dominant, cls):
                drift.append(
                    {
                        "kind": "type_drift",
                        "line": line,
                        "column": name,
                        "expected": dominant,
                        "actual": cls,
                    }
                )
    return columns, drift


def profile_csv_text(text: str) -> dict[str, object]:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report.

    Raises :class:`ValueError` when ``text`` is not a string.  Empty input
    (or input with no non-blank header line) yields no columns and no rows.
    """
    if not isinstance(text, str):
        raise ValueError(f"text must be a string, got {type(text).__name__}")
    dialect = _detect_dialect(text)
    records = _parse_records(text, str(dialect["delimiter"]))
    if not records:
        return {"dialect": dialect, "row_count": 0, "columns": [], "anomalies": []}

    header_line, header = records[0]
    width = len(header)
    anomalies: list[dict[str, object]] = []

    seen: dict[str, int] = {}
    for position, name in enumerate(header):
        key = name.strip()
        if key in seen:
            anomalies.append(
                {
                    "kind": "duplicate_header",
                    "line": header_line,
                    "column": key,
                    "first_index": seen[key],
                    "index": position,
                }
            )
        else:
            seen[key] = position

    rows: list[tuple[int, list[str]]] = []
    for line, fields in records[1:]:
        if len(fields) != width:
            anomalies.append(
                {
                    "kind": "ragged_row",
                    "line": line,
                    "expected": width,
                    "actual": len(fields),
                }
            )
        else:
            rows.append((line, fields))

    columns, drift = _profile_columns(header, rows)
    anomalies.extend(drift)
    for column in columns:
        if column["null_rate"] > HIGH_NULL_THRESHOLD:
            anomalies.append(
                {
                    "kind": "high_null",
                    "line": header_line,
                    "column": column["name"],
                    "null_rate": column["null_rate"],
                }
            )
    anomalies.sort(key=lambda a: (a["line"], a["kind"], str(a.get("column", ""))))
    return {
        "dialect": dialect,
        "row_count": len(records) - 1,
        "columns": columns,
        "anomalies": anomalies,
    }
