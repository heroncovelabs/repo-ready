"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

Pure standard library (:mod:`csv`, :mod:`datetime`, :mod:`json`).  The entry
point :func:`profile_csv` takes CSV text and returns a JSON-serializable dict:

- ``dialect``: delimiter, quotechar and line terminator sniffed or given;
- ``columns``: one entry per header column, in header order, with the
  inferred ``type`` (``int``, ``float``, ``bool``, ``iso_date`` or ``string``),
  ``null_count``, ``null_rate``, ``distinct_count``, and ``min``/``max``
  bounds (``None`` when the column has no non-null values);
- ``anomalies``: a list of dicts with ``kind``, ``line`` (1-based physical
  line number of the record) and ``detail``.  Kinds are ``ragged_row``,
  ``duplicate_header``, ``high_null_column`` (``line`` is ``None``, it is a
  column-level finding) and ``type_drift`` (a value that does not match the
  column's inferred type).

Type inference is per column over the non-empty values: a column is ``int``
if every value parses as an int, else ``float`` if every value parses as a
float, else ``bool`` if every value is one of true/false/yes/no/t/f/y/n
words (0 and 1 are read as int first), else ``iso_date`` if every value is a ``YYYY-MM-DD`` date, else
``string``.  Type drift is reported against the inferred type of a column
that is not ``string``: each value that fails the parser of that type is an
anomaly with its line number.

Output is deterministic: columns follow header order, anomalies are sorted by
(line, kind, detail) with column-level findings first.
"""

from __future__ import annotations

import csv
import io
import math
from datetime import date
from typing import Any

__all__ = [
    "DEFAULT_HIGH_NULL_THRESHOLD",
    "TYPES",
    "profile_csv",
]

#: Null rate at or above which a column is reported as high-null.
DEFAULT_HIGH_NULL_THRESHOLD = 0.5

#: Column types from most to least specific.
TYPES = ("int", "float", "bool", "iso_date", "string")

_BOOL_WORDS = {"true", "false", "yes", "no", "t", "f", "y", "n"}


def _is_int(value: str) -> bool:
    try:
        int(value)
    except ValueError:
        return False
    return True


def _is_bool(value: str) -> bool:
    return value.strip().lower() in _BOOL_WORDS


def _is_iso_date(value: str) -> bool:
    if len(value) != 10 or value[4] != "-" or value[7] != "-":
        return False
    try:
        date.fromisoformat(value)
    except ValueError:
        return False
    return True


#: Share of non-null values that must match a type before it is inferred.
#: Values outside the inferred type are reported as ``type_drift``.
DRIFT_THRESHOLD = 0.9

_SNIFF_DELIMITERS = ",;\t|"


def _is_float_finite(value: str) -> bool:
    try:
        return math.isfinite(float(value))
    except ValueError:
        return False


_PARSERS = {
    "int": _is_int,
    "float": _is_float_finite,
    "bool": _is_bool,
    "iso_date": _is_iso_date,
}


def _sniff_delimiter(text: str) -> str:
    """Return the delimiter csv.Sniffer picks, or ',' when it cannot decide."""
    sample = text[:4096]
    try:
        return csv.Sniffer().sniff(sample, delimiters=_SNIFF_DELIMITERS).delimiter
    except csv.Error:
        return ","


def _read_records(text: str, delimiter: str, quotechar: str) -> list[tuple[int, list[str]]]:
    """Return ``(1-based start line, fields)`` for every non-blank record."""
    # strict=True makes an unterminated quoted field raise csv.Error at EOF.
    reader = csv.reader(
        io.StringIO(text), delimiter=delimiter, quotechar=quotechar, strict=True
    )
    records: list[tuple[int, list[str]]] = []
    try:
        while True:
            start = reader.line_num + 1
            try:
                row = next(reader)
            except StopIteration:
                break
            if row:
                records.append((start, row))
    except csv.Error as exc:
        raise ValueError(f"malformed CSV: {exc}") from None
    return records


def _infer_type(values: list[str]) -> str:
    """Return the most specific type matching at least DRIFT_THRESHOLD of values."""
    if not values:
        return "string"
    for type_name in ("int", "float", "bool", "iso_date"):
        parse = _PARSERS[type_name]
        matches = sum(1 for v in values if parse(v))
        if matches / len(values) >= DRIFT_THRESHOLD:
            return type_name
    return "string"


def _bounds(values: list[str], type_name: str) -> tuple[Any, Any]:
    if type_name == "bool" or not values:
        return None, None
    if type_name == "string":
        return min(values), max(values)
    # Drifted values (not matching the inferred type) are excluded from bounds.
    values = [v for v in values if _PARSERS[type_name](v)]
    if not values:
        return None, None
    if type_name == "iso_date":  # ISO dates compare correctly as strings.
        return min(values), max(values)
    convert = int if type_name == "int" else float
    numbers = [convert(v) for v in values]
    return min(numbers), max(numbers)


def _validate_args(delimiter: str | None, quotechar: str, threshold: float) -> None:
    if delimiter is not None and (not isinstance(delimiter, str) or len(delimiter) != 1):
        raise ValueError("delimiter must be a single character")
    if not isinstance(quotechar, str) or len(quotechar) != 1:
        raise ValueError("quotechar must be a single character")
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise ValueError("high_null_threshold must be a number")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("high_null_threshold must be between 0 and 1")


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    quotechar: str = '"',
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a JSON-serializable report.

    ``delimiter`` is sniffed from the text when ``None``.  Empty or blank
    input yields no columns and no anomalies.  Raises :class:`ValueError`
    for a non-string ``text``, malformed arguments or malformed CSV.
    """
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    _validate_args(delimiter, quotechar, high_null_threshold)
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    dialect = {"delimiter": delimiter, "quotechar": quotechar}

    records = _read_records(text, delimiter, quotechar)
    if not records:
        return {"dialect": dialect, "columns": [], "anomalies": []}

    header_line, header = records[0]
    names = [name.strip() for name in header]
    anomalies: list[dict[str, Any]] = []

    seen: dict[str, int] = {}
    for index, name in enumerate(names, start=1):
        if name in seen:
            anomalies.append({
                "kind": "duplicate_header",
                "line": header_line,
                "detail": f"column {name!r} at position {index} repeats position {seen[name]}",
            })
        else:
            seen[name] = index

    body = []
    for line, row in records[1:]:
        if len(row) != len(names):
            anomalies.append({
                "kind": "ragged_row",
                "line": line,
                "detail": f"expected {len(names)} fields, got {len(row)}",
            })
        else:
            body.append((line, row))

    total = len(body)
    columns: list[dict[str, Any]] = []
    for col, name in enumerate(names):
        cells = [(line, row[col].strip()) for line, row in body]
        present = [(line, v) for line, v in cells if v != ""]
        values = [v for _, v in present]
        null_count = total - len(present)
        null_rate = round(null_count / total, 4) if total else 0.0
        type_name = _infer_type(values)
        if type_name != "string":
            parse = _PARSERS[type_name]
            for line, v in present:
                if not parse(v):
                    anomalies.append({
                        "kind": "type_drift",
                        "line": line,
                        "detail": f"column {name!r} expected {type_name}, got {v!r}",
                    })
        low, high = _bounds(values, type_name)
        if total and null_rate >= high_null_threshold:
            anomalies.append({
                "kind": "high_null_column",
                "line": None,
                "detail": f"column {name!r} null rate {null_rate} >= {high_null_threshold}",
            })
        columns.append({
            "name": name,
            "index": col,
            "type": type_name,
            "null_count": null_count,
            "null_rate": null_rate,
            "distinct_count": len(set(values)),
            "min": low,
            "max": high,
        })

    anomalies.sort(key=lambda a: (a["line"] is not None, a["line"] or 0, a["kind"], a["detail"]))
    return {"dialect": dialect, "columns": columns, "anomalies": anomalies}
