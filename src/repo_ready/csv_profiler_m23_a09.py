"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

The profiler reads CSV text with the standard library :mod:`csv` module only.
The delimiter is detected with :class:`csv.Sniffer` among ``,``, ``;``, tab
and ``|`` (falling back to ``,``) unless one is given explicitly.  Blank
records are ignored; the first non-blank record is the header.

Values are stripped of surrounding whitespace before classification.  A value
is null when it is empty or one of ``NA``, ``N/A``, ``NULL`` or ``None``
(case-insensitive).  Every other value has exactly one kind:

``bool``
    ``true`` or ``false`` (case-insensitive).
``int``
    An optionally signed run of decimal digits.
``float``
    A finite decimal or exponent literal that is not an ``int``.
``iso_date``
    A valid calendar date written ``YYYY-MM-DD``.
``string``
    Anything else.

A column's type is its dominant kind: ``float`` absorbs ``int`` values when
both occur, and ties prefer the more general type (``string``, ``float``,
``iso_date``, ``bool``, ``int``).  A column without values is ``string``.
``min`` and ``max`` cover the values conforming to the column type (numbers,
booleans, ISO date strings, or strings compared lexicographically).

Anomalies
---------
``ragged_rows``
    Records whose field count differs from the header's.  Missing cells count
    as null; extra cells are ignored for profiling.
``duplicate_headers``
    Header names used by more than one column.
``high_null_columns``
    Columns whose null rate is at least ``null_threshold`` (only when the
    file has data rows).
``type_drift``
    Non-null cells that do not conform to their column's type.

Line numbers are 1-based physical lines of the input; a record spanning
several lines (quoted newlines) is reported at the line where it starts.
Reports contain only JSON-serializable values and are fully deterministic:
columns follow header order and anomalies are sorted by line and column.
"""

import csv
import io
import math
import re
from collections import Counter
from datetime import date

__all__ = ["CANDIDATE_DELIMITERS", "NULL_TOKENS", "TYPES", "classify_value", "profile_csv"]

CANDIDATE_DELIMITERS = ",;\t|"
NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})
TYPES = ("int", "float", "bool", "iso_date", "string")

# Tie-break preference when two types are equally dominant: most general first.
_GENERALITY = ("string", "float", "iso_date", "bool", "int")

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def classify_value(raw: str) -> str | None:
    """Return the kind of a single cell, or ``None`` when it is null."""
    value = raw.strip()
    if value.lower() in NULL_TOKENS:
        return None
    if value.lower() in ("true", "false"):
        return "bool"
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value) and math.isfinite(float(value)):
        return "float"
    if _DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _conforms(kind: str, column_type: str) -> bool:
    return kind == column_type or column_type == "string" or (kind, column_type) == ("int", "float")


def _convert(value: str, column_type: str):
    """Return the JSON-serializable bound value of a conforming cell."""
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return value.lower() == "true"
    return value


def _infer_type(kinds: Counter) -> str:
    scores = {
        "int": kinds["int"],
        "float": kinds["int"] + kinds["float"] if kinds["float"] else 0,
        "bool": kinds["bool"],
        "iso_date": kinds["iso_date"],
        "string": kinds["string"],
    }
    return max(_GENERALITY, key=lambda name: (scores[name], -_GENERALITY.index(name)))


def _detect_delimiter(text: str) -> str:
    try:
        return csv.Sniffer().sniff(text, delimiters=CANDIDATE_DELIMITERS).delimiter
    except csv.Error:
        return ","


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    previous_end = 0
    for fields in reader:
        start = previous_end + 1
        previous_end = reader.line_num
        if fields:
            records.append((start, fields))
    return records


def _profile_column(index: int, name: str, cells: list[tuple[int, str]], null_threshold: float):
    """Return ``(column_profile, high_null_issue_or_None, drift_issues)``."""
    null_lines = []
    classified = []
    for line, raw in cells:
        value = raw.strip()
        kind = classify_value(value)
        if kind is None:
            null_lines.append(line)
        else:
            classified.append((line, value, kind))

    column_type = _infer_type(Counter(kind for _, _, kind in classified))
    bounds = []
    drift = []
    for line, value, kind in classified:
        if _conforms(kind, column_type):
            bounds.append(_convert(value, column_type))
        else:
            drift.append(
                {
                    "line": line,
                    "column": index,
                    "name": name,
                    "value": value,
                    "expected": column_type,
                    "actual": kind,
                }
            )

    row_count = len(cells)
    null_rate = round(len(null_lines) / row_count, 6) if row_count else 0.0
    profile = {
        "index": index,
        "name": name,
        "type": column_type,
        "null_count": len(null_lines),
        "null_rate": null_rate,
        "distinct_count": len({value for _, value, _ in classified}),
        "min": min(bounds) if bounds else None,
        "max": max(bounds) if bounds else None,
    }
    high_null = None
    if row_count and null_rate >= null_threshold:
        high_null = {"column": index, "name": name, "null_rate": null_rate, "lines": null_lines}
    return profile, high_null, drift


def profile_csv(text, *, delimiter=None, null_threshold=0.5) -> dict:
    """Profile CSV ``text`` and detect data-quality anomalies.

    Args:
        text: The CSV document as a ``str``; other types raise ``TypeError``.
        delimiter: A one-character delimiter, or ``None`` to detect it.
        null_threshold: Null rate (between 0 and 1) at or above which a
            column is reported as high-null; out-of-range values raise
            ``ValueError``.

    Returns:
        A dict with ``dialect`` (``delimiter``), ``header_line`` (``None``
        for empty input), ``row_count``, ``column_count``, ``columns`` (one
        profile per header column with 1-based ``index``, ``name``, ``type``,
        ``null_count``, ``null_rate``, ``distinct_count``, ``min`` and
        ``max``) and ``anomalies`` (``ragged_rows``, ``duplicate_headers``,
        ``high_null_columns`` and ``type_drift`` lists).
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    if isinstance(null_threshold, bool) or not isinstance(null_threshold, (int, float)):
        raise TypeError(f"null_threshold must be a number, got {type(null_threshold).__name__}")
    if not 0 <= null_threshold <= 1:
        raise ValueError(f"null_threshold must be between 0 and 1, got {null_threshold}")
    if delimiter is None:
        delimiter = _detect_delimiter(text)
    elif not isinstance(delimiter, str) or len(delimiter) != 1:
        raise ValueError(f"delimiter must be a single character, got {delimiter!r}")

    records = _read_records(text, delimiter)
    report = {
        "dialect": {"delimiter": delimiter},
        "header_line": None,
        "row_count": 0,
        "column_count": 0,
        "columns": [],
        "anomalies": {
            "ragged_rows": [],
            "duplicate_headers": [],
            "high_null_columns": [],
            "type_drift": [],
        },
    }
    if not records:
        return report

    (header_line, header), rows = records[0], records[1:]
    names = [name.strip() for name in header]
    anomalies = report["anomalies"]
    report.update(header_line=header_line, row_count=len(rows), column_count=len(names))

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(names, start=1):
        positions.setdefault(name, []).append(index)
    for name, columns in positions.items():
        if len(columns) > 1:
            anomalies["duplicate_headers"].append({"name": name, "columns": columns, "line": header_line})
    anomalies["duplicate_headers"].sort(key=lambda issue: issue["columns"][0])

    for line, fields in rows:
        if len(fields) != len(names):
            anomalies["ragged_rows"].append({"line": line, "expected": len(names), "actual": len(fields)})

    for position, name in enumerate(names):
        cells = [(line, fields[position] if position < len(fields) else "") for line, fields in rows]
        profile, high_null, drift = _profile_column(position + 1, name, cells, null_threshold)
        report["columns"].append(profile)
        if high_null is not None:
            anomalies["high_null_columns"].append(high_null)
        anomalies["type_drift"].extend(drift)
    anomalies["type_drift"].sort(key=lambda issue: (issue["line"], issue["column"]))
    return report
