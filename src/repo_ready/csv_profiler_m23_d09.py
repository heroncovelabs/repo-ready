"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard :mod:`csv` module and
returns a JSON-serializable report.  The first non-blank record is the
header; blank lines are skipped everywhere.

Dialect
-------
Unless a ``delimiter`` is given, it is chosen from ``,``, ``;``, tab and
``|``: the candidate for which the most of the first records split into the
same number (more than one) of fields as the header wins, ties going to the
earlier candidate.  Comma is used when no candidate splits anything.

Cell types
----------
Cells are stripped of surrounding whitespace and classified, in order, as
``null`` (empty or one of :data:`NULL_TOKENS`, case-insensitive), ``bool``
(``true``/``false``, case-insensitive), ``int``, ``float`` (finite decimal
or exponent notation), ``iso_date`` (a valid ``YYYY-MM-DD`` calendar date)
or ``string``.  Cells missing from short rows count as null.

Column profile
--------------
A column's ``type`` is the kind shared by all its non-null cells, with
``int`` widening to ``float`` when both appear.  Mixed kinds, or no non-null
cells at all, give ``string``.  ``null_rate`` is rounded to six decimals,
``distinct_count`` counts distinct non-null cells and ``min``/``max`` are
computed over non-null cells in the column's type (numbers, booleans, or
lexicographic strings for ``iso_date`` and ``string``); they are ``None``
when the column has no non-null cells.

Anomalies
---------
``ragged_row``
    A record whose field count differs from the header's.
``duplicate_header``
    A header name used by more than one column (reported once per name).
``high_null``
    A column whose null rate is above ``null_threshold``; ``null_lines``
    lists the lines of its null cells.
``type_drift``
    In a column with mixed kinds, a cell whose kind differs from the
    column's dominant kind (the most frequent one, ties broken by the order
    ``int``, ``float``, ``bool``, ``iso_date``, ``string``; ``int`` cells do
    not drift from a ``float`` majority).

Every anomaly carries the exact 1-based ``line`` where its record starts
(``duplicate_header`` and ``high_null`` point at the header line).
Columns are listed in header order and anomalies are sorted by line, column
index and kind, so identical input always yields an identical report.
"""

import csv
import io
import math
import re
from collections import Counter
from datetime import date

__all__ = ["CANDIDATE_DELIMITERS", "NULL_TOKENS", "classify_cell", "profile_csv"]

CANDIDATE_DELIMITERS = (",", ";", "\t", "|")
NULL_TOKENS = frozenset({"", "na", "n/a", "nan", "null", "none"})

_TYPE_ORDER = ("int", "float", "bool", "iso_date", "string")
_SNIFF_RECORDS = 20

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+(?:\.\d*)?[eE][+-]?\d+|\.\d+[eE][+-]?\d+)")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def classify_cell(value: str) -> str:
    """Return the kind of a single raw cell value."""
    text = value.strip()
    if text.lower() in NULL_TOKENS:
        return "null"
    if text.lower() in ("true", "false"):
        return "bool"
    if _INT_RE.fullmatch(text):
        return "int"
    if _FLOAT_RE.fullmatch(text) and math.isfinite(float(text)):
        return "float"
    if _DATE_RE.fullmatch(text):
        try:
            date.fromisoformat(text)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _records(text: str, delimiter: str):
    """Yield ``(start_line, fields)`` for every non-blank CSV record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    start = 1
    for fields in reader:
        if fields:
            yield start, fields
        start = reader.line_num + 1


def _sniff_delimiter(text: str) -> str:
    best, best_score = ",", 0
    for candidate in CANDIDATE_DELIMITERS:
        sample = []
        for _, fields in _records(text, candidate):
            sample.append(len(fields))
            if len(sample) == _SNIFF_RECORDS:
                break
        if not sample or sample[0] < 2:
            continue
        score = sample.count(sample[0])
        if score > best_score:
            best, best_score = candidate, score
    return best


def _column_type(kinds: Counter) -> str:
    present = set(kinds)
    if len(present) == 1:
        return present.pop()
    if present == {"int", "float"}:
        return "float"
    return "string"


def _dominant_kind(kinds: Counter) -> str:
    if "float" in kinds:
        kinds = kinds.copy()
        kinds["float"] += kinds.pop("int", 0)
    return max(_TYPE_ORDER, key=lambda kind: (kinds.get(kind, 0), -_TYPE_ORDER.index(kind)))


def _typed_value(text: str, column_type: str):
    if column_type == "int":
        return int(text)
    if column_type == "float":
        return float(text)
    if column_type == "bool":
        return text.lower() == "true"
    return text


def _profile_column(
    index: int, name: str, cells: list, row_count: int, header_line: int, null_threshold: float
):
    """Return ``(column_profile, anomalies)`` for one column's ``(line, text, kind)`` cells."""
    non_null = [(line, text, kind) for line, text, kind in cells if kind != "null"]
    kinds = Counter(kind for _, _, kind in non_null)
    column_type = _column_type(kinds) if kinds else "string"
    values = [_typed_value(text, column_type) for _, text, _ in non_null]
    null_count = row_count - len(non_null)
    null_rate = round(null_count / row_count, 6) if row_count else 0.0
    profile = {
        "index": index,
        "name": name,
        "type": column_type,
        "null_count": null_count,
        "null_rate": null_rate,
        "distinct_count": len({text for _, text, _ in non_null}),
        "min": min(values) if values else None,
        "max": max(values) if values else None,
    }

    anomalies = []
    if null_rate > null_threshold:
        anomalies.append(
            {
                "kind": "high_null",
                "line": header_line,
                "column": name,
                "column_index": index,
                "null_rate": null_rate,
                "null_lines": [line for line, _, kind in cells if kind == "null"],
            }
        )
    if len(kinds) > 1 and column_type == "string":
        expected = _dominant_kind(kinds)
        for line, text, kind in non_null:
            if kind == expected or (expected == "float" and kind == "int"):
                continue
            anomalies.append(
                {
                    "kind": "type_drift",
                    "line": line,
                    "column": name,
                    "column_index": index,
                    "expected": expected,
                    "actual": kind,
                    "value": text,
                }
            )
    return profile, anomalies


def profile_csv(text: str, *, delimiter: str | None = None, null_threshold: float = 0.5) -> dict:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report.

    The report holds ``dialect``, ``header_line`` (``None`` for empty input),
    ``row_count``, ``columns`` in header order and sorted ``anomalies``.
    """
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    report = {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "anomalies": [],
    }
    records = _records(text, delimiter)
    try:
        header_line, header = next(records)
    except StopIteration:
        return report
    header = [name.strip() for name in header]
    rows = list(records)
    anomalies = []

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header):
        positions.setdefault(name, []).append(index)
    for name, indexes in positions.items():
        if len(indexes) > 1:
            anomalies.append(
                {
                    "kind": "duplicate_header",
                    "line": header_line,
                    "column": name,
                    "column_index": indexes[1],
                    "column_indexes": indexes,
                }
            )

    for line, fields in rows:
        if len(fields) != len(header):
            anomalies.append(
                {
                    "kind": "ragged_row",
                    "line": line,
                    "expected_fields": len(header),
                    "actual_fields": len(fields),
                }
            )

    columns = []
    for index, name in enumerate(header):
        cells = []
        for line, fields in rows:
            text_value = fields[index].strip() if index < len(fields) else ""
            cells.append((line, text_value, classify_cell(text_value)))
        profile, column_anomalies = _profile_column(
            index, name, cells, len(rows), header_line, null_threshold
        )
        columns.append(profile)
        anomalies.extend(column_anomalies)

    anomalies.sort(key=lambda a: (a["line"], a.get("column_index", -1), a["kind"]))

    report.update(header_line=header_line, row_count=len(rows), columns=columns, anomalies=anomalies)
    return report
