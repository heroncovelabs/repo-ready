"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

Pure standard library (:mod:`csv`, :mod:`datetime`, :mod:`re`).  The entry
point is :func:`profile_csv`, which takes CSV text and returns a plain,
JSON-serializable dict:

- ``dialect``: delimiter, quote character and line terminator detected from
  the sample (``delimiter`` is one of ``, ; \\t |``; defaults to ``,``).
- ``columns``: one entry per header column, in header order, with ``name``,
  ``index``, ``type`` (``int``, ``float``, ``bool``, ``iso_date``, ``string``
  or ``empty``), ``null_count``, ``null_rate``, ``distinct_count``, and
  ``min``/``max`` bounds (``None`` unless the type is numeric or iso_date).
- ``anomalies``: a list of dicts with ``kind``, ``line`` (1-based physical
  line number of the CSV record start), ``column`` (or ``None``) and
  ``detail``.  Kinds are ``ragged_row``, ``duplicate_header``,
  ``high_null_column`` and ``type_drift``.
- ``row_count``: number of data records (header excluded).

Type inference per column ignores empty cells.  A column's type is the
narrowest of ``bool`` < ``int`` < ``float`` < ``iso_date`` < ``string`` that
fits every non-empty value; a column with only empty cells is ``empty``.
Type drift marks a data row whose non-empty value does not fit the type that
the column settled on (for example, ``"abc"`` in an otherwise integer column).
"""

from __future__ import annotations

import csv
import io
import re
from collections.abc import Sequence
from datetime import date
from typing import Any

__all__ = [
    "ANOMALY_KINDS",
    "DELIMITERS",
    "HIGH_NULL_RATE",
    "profile_csv",
]

#: Anomaly kinds reported in ``anomalies``.
ANOMALY_KINDS = ("ragged_row", "duplicate_header", "high_null_column", "type_drift")

#: Null rate at or above which a column is reported as ``high_null_column``.
HIGH_NULL_RATE = 0.5

#: Share of non-empty values that must fit a column's settled type.
TYPE_FIT_RATIO = 0.8

#: Candidate delimiters considered by the dialect sniffer.
DELIMITERS = (",", ";", "\t", "|")

_BOOL_VALUES = frozenset({"true", "false"})
_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

# Ordered from narrowest to widest; a column takes the first type all values fit.
_TYPE_ORDER = ("bool", "int", "float", "iso_date", "string")


def _is_bool(value: str) -> bool:
    return value.lower() in _BOOL_VALUES


def _is_int(value: str) -> bool:
    return _INT_RE.match(value) is not None


def _is_float(value: str) -> bool:
    return _FLOAT_RE.match(value) is not None


def _is_iso_date(value: str) -> bool:
    if _ISO_DATE_RE.match(value) is None:
        return False
    try:
        date.fromisoformat(value)
    except ValueError:
        return False
    return True


_CHECKS = {
    "bool": _is_bool,
    "int": _is_int,
    "float": _is_float,
    "iso_date": _is_iso_date,
    "string": lambda value: True,
}


def _fits(type_name: str, value: str) -> bool:
    return _CHECKS[type_name](value)


def _sniff_dialect(text: str) -> dict[str, str]:
    """Pick the delimiter from the first lines; ``csv.Sniffer`` is avoided
    because its guesses are not stable across Python versions."""
    first_lines = [line for line in text.splitlines()[:20] if line.strip()]
    delimiter = ","
    best = -1
    for candidate in DELIMITERS:
        counts = [line.count(candidate) for line in first_lines]
        if not counts or counts[0] == 0:
            continue
        # Prefer the candidate that appears the same number of times on every line.
        consistent = sum(1 for c in counts if c == counts[0])
        score = consistent * 1000 + counts[0]
        if score > best:
            best = score
            delimiter = candidate
    terminator = "\r\n" if "\r\n" in text else "\n"
    return {"delimiter": delimiter, "quotechar": '"', "lineterminator": terminator}


def _iter_records(text: str, dialect: dict[str, str]) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` per CSV record; blank lines are skipped."""
    reader = csv.reader(
        io.StringIO(text, newline=""),
        delimiter=dialect["delimiter"],
        quotechar=dialect["quotechar"],
        strict=False,
    )
    records: list[tuple[int, list[str]]] = []
    while True:
        start = reader.line_num + 1
        try:
            fields = next(reader)
        except StopIteration:
            break
        if not fields or all(f == "" for f in fields):
            continue
        records.append((start, fields))
    return records


def _settle_type(non_empty: list[str]) -> str:
    """Narrowest type fitting at least ``TYPE_FIT_RATIO`` of the values.

    Values that do not fit the settled type are reported as type drift.
    """
    for candidate in _TYPE_ORDER:
        fitting = sum(1 for v in non_empty if _fits(candidate, v))
        if fitting >= TYPE_FIT_RATIO * len(non_empty):
            return candidate
    return "string"


def _column_profile(index: int, name: str, values: list[str]) -> dict[str, Any]:
    non_empty = [v for v in values if v != ""]
    null_count = len(values) - len(non_empty)
    column_type = _settle_type(non_empty) if non_empty else "empty"
    fitting = [v for v in non_empty if _fits(column_type, v)]
    minimum: Any = None
    maximum: Any = None
    if column_type in ("int", "float") and fitting:
        caster = int if column_type == "int" else float
        numbers = [caster(v) for v in fitting]
        minimum, maximum = min(numbers), max(numbers)
    elif column_type == "iso_date" and fitting:
        dates = [date.fromisoformat(v) for v in fitting]
        minimum, maximum = min(dates).isoformat(), max(dates).isoformat()
    elif column_type == "bool" and fitting:
        minimum = min(v.lower() for v in fitting)
        maximum = max(v.lower() for v in fitting)
    null_rate = round(null_count / len(values), 6) if values else 0.0
    return {
        "name": name,
        "index": index,
        "type": column_type,
        "null_count": null_count,
        "null_rate": null_rate,
        "distinct_count": len(set(non_empty)),
        "min": minimum,
        "max": maximum,
    }


def _drift_type(column_type: str, value: str) -> bool:
    """True when ``value`` does not fit the column's settled type."""
    return value != "" and not _fits(column_type, value)


def profile_csv(text: str, *, high_null_rate: float = HIGH_NULL_RATE) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic JSON-serializable report.

    The first non-blank record is the header.  Raises :class:`TypeError` when
    ``text`` is not a string and :class:`ValueError` when ``high_null_rate`` is
    outside ``[0, 1]``.  Empty or blank input yields no columns and no rows.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")
    if isinstance(high_null_rate, bool) or not isinstance(high_null_rate, (int, float)):
        raise TypeError("high_null_rate must be a number")
    if not 0 <= high_null_rate <= 1:
        raise ValueError(f"high_null_rate must be within [0, 1], got {high_null_rate}")

    dialect = _sniff_dialect(text)
    records = _iter_records(text, dialect)
    if not records:
        return {
            "dialect": dialect,
            "columns": [],
            "anomalies": [],
            "row_count": 0,
        }

    header_line, header = records[0]
    names = [h.strip() for h in header]
    anomalies: list[dict[str, Any]] = []

    seen: dict[str, int] = {}
    for position, name in enumerate(names):
        if name in seen:
            anomalies.append({
                "kind": "duplicate_header",
                "line": header_line,
                "column": name,
                "detail": f"header {name!r} repeats column {seen[name] + 1}",
            })
        else:
            seen[name] = position

    data = records[1:]
    width = len(names)
    rows: list[tuple[int, list[str]]] = []
    for line, fields in data:
        if len(fields) != width:
            anomalies.append({
                "kind": "ragged_row",
                "line": line,
                "column": None,
                "detail": f"expected {width} fields, found {len(fields)}",
            })
        # Pad short rows and truncate long ones so columns stay aligned.
        padded = (fields + [""] * width)[:width]
        rows.append((line, padded))

    columns: list[dict[str, Any]] = []
    for position, name in enumerate(names):
        values = [fields[position] for _, fields in rows]
        profile = _column_profile(position, name, values)
        columns.append(profile)

        if rows and 0 < profile["null_rate"] >= high_null_rate:
            anomalies.append({
                "kind": "high_null_column",
                "line": header_line,
                "column": name,
                "detail": f"null rate {profile['null_rate']} >= {high_null_rate}",
            })

        column_type = profile["type"]
        if column_type in ("empty", "string"):
            continue
        for line, fields in rows:
            value = fields[position]
            if _drift_type(column_type, value):
                anomalies.append({
                    "kind": "type_drift",
                    "line": line,
                    "column": name,
                    "detail": f"{value!r} is not {column_type}",
                })

    anomalies.sort(key=lambda a: (a["line"], ANOMALY_KINDS.index(a["kind"]), a["column"] or ""))
    return {
        "dialect": dialect,
        "columns": columns,
        "anomalies": anomalies,
        "row_count": len(rows),
    }
