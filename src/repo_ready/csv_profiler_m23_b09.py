"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

Pure standard library (:mod:`csv`, :mod:`datetime`, :mod:`re`).  The public
entry point is :func:`profile_csv`, which takes CSV text and returns a
JSON-serializable dict with:

- ``dialect``: the detected delimiter and quote character;
- ``header``: the header names, in order;
- ``columns``: one profile per column, in header order, each with ``name``,
  ``type`` (``int``, ``float``, ``bool``, ``iso_date``, ``string`` or
  ``empty``), ``null_count``, ``null_rate``, ``distinct_count``, and
  ``min``/``max`` bounds (``None`` unless the column is numeric or a date);
- ``anomalies``: data-quality findings, each a dict with ``kind``,
  ``line`` (1-based physical line number in the text) and ``detail``.

Anomaly kinds:

- ``duplicate_header``: a header name appears more than once (reported on
  the header line, once per repeated name);
- ``ragged_row``: a data row has a different number of fields than the header;
- ``high_null_column``: a column's null rate is at least ``high_null_threshold``;
- ``type_drift``: a non-null value does not match the type of its column
  (reported on that value's line).

A cell is null when it is empty or whitespace-only.  Types are inferred on the
non-null values of a column: the most specific type that fits every value wins,
in the order bool, int, float, iso_date, string.  A column whose values are all
null has type ``empty``.  The type inferred is the one that fits the *majority*
of non-null values; values that do not fit it are reported as ``type_drift``.
This keeps one stray value from changing the column type while still reporting it.

Everything is deterministic: no clock, no randomness, no locale.
"""

from __future__ import annotations

import csv
import io
import re
from collections import Counter
from datetime import date

__all__ = [
    "ANOMALY_KINDS",
    "COLUMN_TYPES",
    "DEFAULT_HIGH_NULL_THRESHOLD",
    "profile_csv",
]

#: Anomaly kinds in the order they are reported.
ANOMALY_KINDS = ("duplicate_header", "ragged_row", "high_null_column", "type_drift")

#: Column types, from most to least specific, with ``empty`` for all-null columns.
COLUMN_TYPES = ("bool", "int", "float", "iso_date", "string", "empty")

DEFAULT_HIGH_NULL_THRESHOLD = 0.5

_BOOL_VALUES = frozenset({"true", "false", "yes", "no", "0", "1"})
_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _fits(value: str, kind: str) -> bool:
    """Return whether a non-null ``value`` is compatible with ``kind``."""
    if kind == "bool":
        return value.lower() in _BOOL_VALUES
    if kind == "int":
        return bool(_INT_RE.match(value))
    if kind == "float":
        return bool(_FLOAT_RE.match(value))
    if kind == "iso_date":
        if not _DATE_RE.match(value):
            return False
        try:
            date.fromisoformat(value)
        except ValueError:
            return False
        return True
    return kind == "string"


def _classify(value: str) -> str:
    """Return the most specific type that ``value`` fits."""
    for kind in ("bool", "int", "float", "iso_date"):
        if _fits(value, kind):
            return kind
    return "string"


def _column_type(values: list[str]) -> str:
    """Return the type that fits the most non-null ``values``.

    The candidate with the highest fit count wins; ties go to the more
    specific type (bool, int, float, iso_date order).  A candidate must fit
    at least half of the values, otherwise the column is ``string``.  This
    keeps a single stray value from demoting a numeric column, and stops
    ``"1"``/``"0"`` alone from making an integer column boolean.
    """
    if not values:
        return "empty"
    total = len(values)
    best, best_fits = "string", 0
    for kind in ("bool", "int", "float", "iso_date"):
        fits = sum(_fits(v, kind) for v in values)
        if fits > best_fits:
            best, best_fits = kind, fits
    return best if best_fits * 2 >= total else "string"


def _sniff_dialect(text: str) -> tuple[str, str]:
    """Return ``(delimiter, quotechar)`` detected from the first lines of ``text``."""
    sample = "\n".join(text.splitlines()[:20])
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        delimiter, quotechar = dialect.delimiter, dialect.quotechar or '"'
    except csv.Error:
        delimiter, quotechar = ",", '"'
    return delimiter, quotechar


def _bounds(values: list[str], kind: str) -> tuple[object, object]:
    """Return ``(min, max)`` of the values that fit ``kind``; ``None`` if not ordered."""
    fitting = [v for v in values if _fits(v, kind)]
    if not fitting or kind in ("bool", "string"):
        return None, None
    if kind == "int":
        nums = [int(v) for v in fitting]
        return min(nums), max(nums)
    if kind == "float":
        nums = [float(v) for v in fitting]
        return min(nums), max(nums)
    # ISO dates in YYYY-MM-DD form order lexicographically.
    return min(fitting), max(fitting)


def _profile_column(name: str, cells: list[tuple[int, str]], threshold: float,
                    anomalies: list[dict[str, object]], header_line: int,
                    total_rows: int) -> dict[str, object]:
    """Build one column profile and append its type-drift and null anomalies."""
    non_null = [(line, value.strip()) for line, value in cells if value.strip()]
    values = [value for _, value in non_null]
    null_count = len(cells) - len(non_null)
    kind = _column_type(values)
    if kind != "empty":
        for line, value in non_null:
            if not _fits(value, kind):
                anomalies.append({
                    "kind": "type_drift",
                    "line": line,
                    "detail": f"column {name!r} expects {kind}, got {value!r}",
                })
    null_rate = round(null_count / total_rows, 4) if total_rows else 0.0
    if total_rows and null_rate >= threshold:
        anomalies.append({
            "kind": "high_null_column",
            "line": header_line,
            "detail": f"column {name!r} null rate {null_rate} >= {threshold}",
        })
    low, high = _bounds(values, kind)
    return {
        "name": name,
        "type": kind,
        "null_count": null_count,
        "null_rate": null_rate,
        "distinct_count": len(set(values)),
        "min": low,
        "max": high,
    }


def profile_csv(text: str, *, high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD) -> dict[str, object]:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report.

    Blank lines are skipped.  The first non-blank line is the header.  Rows whose
    field count differs from the header are reported as ``ragged_row`` and are
    left out of the column statistics and ``row_count``.  ``null_rate`` is the
    null count divided by ``row_count`` (rounded to 4 places).

    Raises :class:`TypeError` when ``text`` is not a string and
    :class:`ValueError` when ``high_null_threshold`` is outside ``[0, 1]``.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}")
    if isinstance(high_null_threshold, bool) or not isinstance(high_null_threshold, (int, float)):
        raise TypeError("high_null_threshold must be a number")
    if not 0 <= high_null_threshold <= 1:
        raise ValueError(f"high_null_threshold must be within [0, 1], got {high_null_threshold!r}")

    delimiter, quotechar = _sniff_dialect(text)
    dialect = {"delimiter": delimiter, "quotechar": quotechar}
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, quotechar=quotechar)

    header: list[str] | None = None
    header_line = 0
    rows: list[tuple[int, list[str]]] = []
    anomalies: list[dict[str, object]] = []
    previous = 0
    for fields in reader:
        start = previous + 1
        previous = reader.line_num
        if not fields or all(not f.strip() for f in fields):
            continue  # blank physical line
        if header is None:
            header = [f.strip() for f in fields]
            header_line = start
            continue
        rows.append((start, fields))

    if header is None:
        return {"dialect": dialect, "header": [], "row_count": 0, "columns": [], "anomalies": []}

    counts = Counter(header)
    for name in header:
        if counts[name] > 1:
            anomalies.append({
                "kind": "duplicate_header",
                "line": header_line,
                "detail": f"header name {name!r} appears {counts[name]} times",
            })
            counts[name] = 0  # report each repeated name once

    good: list[tuple[int, list[str]]] = []
    for line, fields in rows:
        if len(fields) != len(header):
            anomalies.append({
                "kind": "ragged_row",
                "line": line,
                "detail": f"expected {len(header)} fields, got {len(fields)}",
            })
        else:
            good.append((line, fields))

    columns = []
    for index, name in enumerate(header):
        cells = [(line, fields[index]) for line, fields in good]
        columns.append(_profile_column(name, cells, high_null_threshold, anomalies,
                                       header_line, len(good)))

    anomalies.sort(key=lambda a: (a["line"], ANOMALY_KINDS.index(a["kind"]), a["detail"]))
    return {
        "dialect": dialect,
        "header": header,
        "row_count": len(good),
        "columns": columns,
        "anomalies": anomalies,
    }
