"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module and returns a JSON-serializable report.

Dialect
-------
Unless a delimiter is given, it is chosen from ``,``, ``\\t``, ``;`` and
``|`` as the candidate that splits the header line into the most fields
(ties keep that order).  Quoting uses ``"``.  A leading byte order mark is
dropped and blank lines are ignored.

Schema
------
The first non-blank record is the header.  Every cell is stripped and
classified as ``bool`` (``true``/``false``), ``int``, ``float``,
``iso_date`` (``YYYY-MM-DD``) or ``string``.  Empty cells, the tokens
``null``, ``none``, ``na`` and ``n/a`` (case-insensitive), and cells missing
from short rows are nulls.  A column's type is its most common value type,
with ``int`` values counted as ``float`` when the column also holds floats;
ties go to the more general type and an all-null column is ``string``.
``min``/``max`` cover the values matching the column type (ISO dates are
reported as strings) and ``distinct_count`` counts distinct non-null cells.

Anomalies
---------
``ragged_rows``
    Records whose field count differs from the header's.
``duplicate_headers``
    Header names used by more than one column, with 1-based column indexes.
``high_null_columns``
    Columns whose null rate is at least ``high_null_threshold``.
``type_drift``
    Non-null cells whose type does not fit the column type.  ``int`` fits a
    ``float`` column and anything fits a ``string`` column.

Line numbers are 1-based physical lines where a record starts, so quoted
fields spanning several lines are accounted for.  Columns are reported in
header order and every anomaly list has a fixed sort order, so the same
input always yields the same report.
"""

import csv
import io
import re
from collections import Counter
from datetime import date

__all__ = ["CANDIDATE_DELIMITERS", "NULL_TOKENS", "TYPES", "profile_csv"]

CANDIDATE_DELIMITERS = (",", "\t", ";", "|")
NULL_TOKENS = frozenset({"", "null", "none", "na", "n/a"})
# Ordered from most specific to most general; used to break ties.
TYPES = ("bool", "int", "float", "iso_date", "string")

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _value_type(value: str) -> str:
    if value.lower() in ("true", "false"):
        return "bool"
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value):
        return "float"
    if _DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _column_type(type_counts: Counter) -> str:
    if not type_counts:
        return "string"
    merged = dict(type_counts)
    if "int" in merged and "float" in merged:
        merged["float"] += merged.pop("int")
    return max(merged, key=lambda name: (merged[name], TYPES.index(name)))


def _fits(value_type: str, column_type: str) -> bool:
    return (
        value_type == column_type
        or column_type == "string"
        or (value_type == "int" and column_type == "float")
    )


def _convert(value: str, value_type: str) -> object:
    if value_type == "bool":
        return value.lower() == "true"
    if value_type == "int":
        return int(value)
    if value_type == "float":
        return float(value)
    return value  # ISO dates order correctly as strings.


def _detect_delimiter(text: str) -> str:
    first_line = next((line for line in text.splitlines() if line.strip()), "")
    widths = [
        len(next(csv.reader([first_line], delimiter=candidate), []))
        for candidate in CANDIDATE_DELIMITERS
    ]
    return CANDIDATE_DELIMITERS[widths.index(max(widths))]


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    previous_end = 0
    for fields in reader:
        start_line = previous_end + 1
        previous_end = reader.line_num
        if any(field.strip() for field in fields):
            records.append((start_line, fields))
    return records


def _profile_column(
    index: int, name: str, cells: list[tuple[int, str | None]], row_count: int
) -> tuple[dict, list[dict]]:
    typed = [(line, value, _value_type(value)) for line, value in cells if value is not None]
    type_counts = Counter(value_type for _, _, value_type in typed)
    column_type = _column_type(type_counts)

    if column_type == "string":
        bounded = [value for _, value, _ in typed]
    else:
        bounded = [
            _convert(value, column_type)
            for _, value, value_type in typed
            if _fits(value_type, column_type)
        ]
    null_count = row_count - len(typed)

    profile = {
        "index": index,
        "name": name,
        "type": column_type,
        "count": len(typed),
        "null_count": null_count,
        "null_rate": round(null_count / row_count, 4) if row_count else 0.0,
        "distinct_count": len({value for _, value, _ in typed}),
        "min": min(bounded) if bounded else None,
        "max": max(bounded) if bounded else None,
        "type_counts": {t: type_counts[t] for t in TYPES if type_counts[t]},
    }
    drift = [
        {
            "line": line,
            "column": name,
            "column_index": index,
            "value": value,
            "expected": column_type,
            "actual": value_type,
        }
        for line, value, value_type in typed
        if not _fits(value_type, column_type)
    ]
    return profile, drift


def profile_csv(
    text: str, *, delimiter: str | None = None, high_null_threshold: float = 0.5
) -> dict:
    """Profile CSV ``text`` and return a deterministic JSON-serializable report.

    The report has ``dialect``, ``header_line`` (``None`` for empty input),
    ``row_count``, ``columns`` in header order, and ``anomalies`` holding the
    ``ragged_rows``, ``duplicate_headers``, ``high_null_columns`` and
    ``type_drift`` lists described in the module docstring.
    """
    if not 0.0 <= high_null_threshold <= 1.0:
        raise ValueError("high_null_threshold must be between 0 and 1")
    text = text.removeprefix("\N{ZERO WIDTH NO-BREAK SPACE}")
    if delimiter is None:
        delimiter = _detect_delimiter(text)

    records = _read_records(text, delimiter)
    anomalies: dict[str, list[dict]] = {
        "ragged_rows": [],
        "duplicate_headers": [],
        "high_null_columns": [],
        "type_drift": [],
    }
    report = {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "anomalies": anomalies,
    }
    if not records:
        return report

    header_line, raw_header = records[0]
    header = [name.strip() for name in raw_header]
    rows = records[1:]
    report["header_line"] = header_line
    report["row_count"] = len(rows)

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header, start=1):
        positions.setdefault(name, []).append(index)
    anomalies["duplicate_headers"] = [
        {"name": name, "line": header_line, "columns": indexes}
        for name, indexes in positions.items()
        if len(indexes) > 1
    ]

    for line, fields in rows:
        if len(fields) != len(header):
            anomalies["ragged_rows"].append(
                {"line": line, "expected": len(header), "actual": len(fields)}
            )

    for position, name in enumerate(header):
        cells = []
        for line, fields in rows:
            value = fields[position].strip() if position < len(fields) else ""
            cells.append((line, None if value.lower() in NULL_TOKENS else value))
        profile, drift = _profile_column(position + 1, name, cells, len(rows))
        report["columns"].append(profile)
        anomalies["type_drift"].extend(drift)
        if rows and profile["null_rate"] >= high_null_threshold:
            anomalies["high_null_columns"].append(
                {"column": name, "column_index": position + 1, "null_rate": profile["null_rate"]}
            )

    anomalies["type_drift"].sort(key=lambda item: (item["line"], item["column_index"]))
    return report
