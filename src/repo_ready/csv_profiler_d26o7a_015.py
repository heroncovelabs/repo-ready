"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

Pure standard library (:mod:`csv`, :mod:`datetime`, :mod:`re`).  The entry
point is :func:`profile_csv`, which takes CSV text and returns a plain
``dict`` that :func:`json.dumps` accepts.  The same input always gives the
same report.

Dialect
    The delimiter is taken from the ``delimiter`` argument when given.
    Otherwise the candidates ``,``, ``;``, tab and ``|`` are tried on the
    header record and the one producing the most fields wins, ties going to
    the earliest candidate.  Without any candidate producing more than one
    field, ``,`` is used.

Records
    The first non-blank record is the header.  Blank lines are skipped.  A
    data record whose field count differs from the header is *ragged*: it is
    reported and left out of the column statistics.  Every other data record
    is *well formed*.  ``row_count`` counts the well-formed records.

Column types
    A non-null cell (stripped; an empty cell is null) is classified as
    ``bool`` (``true``/``false``, any case), ``int``, ``float``, ``iso_date``
    (``YYYY-MM-DD``, a real calendar date) or ``string``.  Once a column holds
    at least one ``float`` cell, its ``int`` cells count as ``float``.  The
    column type is the most common class among its non-null cells; a tie goes
    to the class that appears first.  A column with no non-null cells is
    ``string``.

    Every other non-null cell is *type drift*.  It is reported with its
    1-based physical line number, even in a short column.

Findings
    ``ragged_rows``, ``duplicate_headers``, ``high_null_columns`` and
    ``type_drift`` are lists sorted by line, then column.  A column is
    high-null when its null rate is strictly greater than ``high_null_threshold``.

Bounds
    ``min`` and ``max`` range over the conforming cells of the column type.
    They are ``int`` for ``int`` columns, ``float`` for ``float`` columns,
    ISO strings for ``iso_date`` and ``string`` columns, and ``None`` for
    ``bool`` columns and for columns with no conforming cells.
"""

from __future__ import annotations

import csv
import datetime as _dt
import io
import re
from collections import Counter
from typing import Any

__all__ = ["profile_csv", "detect_delimiter", "CANDIDATE_DELIMITERS"]

CANDIDATE_DELIMITERS: tuple[str, ...] = (",", ";", "\t", "|")

DEFAULT_HIGH_NULL_THRESHOLD = 0.5

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_BOOL_VALUES = frozenset({"true", "false"})


def _parse_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank CSV record.

    A line holding only whitespace is blank.
    """
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records: list[tuple[int, list[str]]] = []
    previous_end = 0
    for fields in reader:
        start = previous_end + 1
        previous_end = reader.line_num
        if fields and not (len(fields) == 1 and not fields[0].strip()):
            records.append((start, fields))
    return records


def detect_delimiter(text: str) -> str:
    """Pick the delimiter that splits the first non-blank line into most fields."""
    best = ","
    best_count = 1
    for candidate in CANDIDATE_DELIMITERS:
        records = _parse_records(text, candidate)
        if not records:
            return ","
        count = len(records[0][1])
        if count > best_count:
            best, best_count = candidate, count
    return best


def _classify(value: str) -> str:
    """Classify one stripped, non-empty cell."""
    if value.lower() in _BOOL_VALUES:
        return "bool"
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value):
        return "float"
    if _DATE_RE.fullmatch(value):
        try:
            _dt.date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _profile_column(index: int, cells: list[tuple[int, str]]) -> dict[str, Any]:
    """Profile one column.

    ``cells`` holds ``(line, raw_value)`` for each well-formed record.
    Returns the column report and the drift findings for it.
    """
    values = [(line, raw.strip()) for line, raw in cells]
    nonnull = [(line, value) for line, value in values if value]
    null_count = len(values) - len(nonnull)

    labels = [(line, value, _classify(value)) for line, value in nonnull]
    has_float = any(label == "float" for _, _, label in labels)

    def effective(label: str) -> str:
        return "float" if has_float and label == "int" else label

    eff_labels = [(line, value, effective(label)) for line, value, label in labels]
    counts: Counter[str] = Counter()
    first_seen: dict[str, int] = {}
    for position, (_, _, label) in enumerate(eff_labels):
        counts[label] += 1
        first_seen.setdefault(label, position)
    if counts:
        column_type = max(first_seen, key=lambda lbl: (counts[lbl], -first_seen[lbl]))
    else:
        column_type = "string"

    drift: list[dict[str, Any]] = []
    conforming: list[str] = []
    for line, value, label in eff_labels:
        if label != column_type:
            drift.append(
                {
                    "line": line,
                    "column": index + 1,
                    "value": value,
                    "expected_type": column_type,
                    "actual_type": label,
                }
            )
        else:
            conforming.append(value)

    minimum: Any = None
    maximum: Any = None
    if conforming and column_type in ("int", "float"):
        numbers = [float(v) if column_type == "float" else int(v) for v in conforming]
        minimum, maximum = min(numbers), max(numbers)
    elif conforming and column_type in ("iso_date", "string"):
        minimum, maximum = min(conforming), max(conforming)

    total = len(values)
    report = {
        "index": index + 1,
        "type": column_type,
        "null_count": null_count,
        "null_rate": round(null_count / total, 6) if total else 0.0,
        "distinct_count": len({value for _, value in nonnull}),
        "min": minimum,
        "max": maximum,
        "drift_count": len(drift),
    }
    return {"report": report, "drift": drift}


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic, JSON-serialisable report.

    The report keys are ``delimiter``, ``header``, ``row_count``, ``columns``
    (in header order) and ``findings`` (``ragged_rows``, ``duplicate_headers``,
    ``high_null_columns``, ``type_drift``).  See the module docstring for the
    rules.

    Raises :class:`TypeError` if ``text`` is not a string or ``delimiter`` is
    not a one-character string, and :class:`ValueError` if
    ``high_null_threshold`` is outside ``[0, 1]``.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if delimiter is not None and (not isinstance(delimiter, str) or len(delimiter) != 1):
        raise TypeError("delimiter must be a one-character string")
    if not 0.0 <= high_null_threshold <= 1.0:
        raise ValueError("high_null_threshold must be between 0 and 1")

    if delimiter is None:
        delimiter = detect_delimiter(text)

    records = _parse_records(text, delimiter)
    if not records:
        return {
            "delimiter": delimiter,
            "header": [],
            "row_count": 0,
            "columns": [],
            "findings": {
                "ragged_rows": [],
                "duplicate_headers": [],
                "high_null_columns": [],
                "type_drift": [],
            },
        }

    header_line, raw_header = records[0]
    header = [name.strip() for name in raw_header]
    width = len(header)

    ragged: list[dict[str, Any]] = []
    good: list[tuple[int, list[str]]] = []
    for line, fields in records[1:]:
        if len(fields) != width:
            ragged.append(
                {"line": line, "expected_fields": width, "actual_fields": len(fields)}
            )
        else:
            good.append((line, fields))

    name_columns: dict[str, list[int]] = {}
    for position, name in enumerate(header):
        name_columns.setdefault(name, []).append(position + 1)
    duplicates = [
        {"name": name, "columns": cols, "line": header_line}
        for name, cols in name_columns.items()
        if len(cols) > 1
    ]
    duplicates.sort(key=lambda d: d["columns"][0])

    columns: list[dict[str, Any]] = []
    drift: list[dict[str, Any]] = []
    for index, name in enumerate(header):
        cells = [(line, fields[index]) for line, fields in good]
        result = _profile_column(index, cells)
        result["report"]["name"] = name
        columns.append(result["report"])
        drift.extend(result["drift"])

    drift.sort(key=lambda d: (d["line"], d["column"]))
    ragged.sort(key=lambda d: d["line"])
    high_null = [
        {"column": col["index"], "name": col["name"], "null_rate": col["null_rate"]}
        for col in columns
        if col["null_rate"] > high_null_threshold
    ]

    return {
        "delimiter": delimiter,
        "header": header,
        "row_count": len(good),
        "columns": columns,
        "findings": {
            "ragged_rows": ragged,
            "duplicate_headers": duplicates,
            "high_null_columns": high_null,
            "type_drift": drift,
        },
    }
