"""Profile CSV text and detect data-quality anomalies.

:func:`profile_csv` takes CSV text whose first non-blank record is the
header and returns a JSON-serializable report:

``dialect``
    The ``delimiter`` and ``quotechar`` used.  Unless a delimiter is given,
    it is sniffed with :class:`csv.Sniffer` from ``,``, ``;``, tab and ``|``,
    falling back to ``,``.
``row_count``
    Number of non-blank data records.
``columns``
    One entry per header cell, in header order, with ``index``, ``name``,
    inferred ``type``, ``null_count``, ``null_rate``, ``distinct_count``,
    ``min`` and ``max``.
``anomalies``
    Issues sorted by line, column index and kind.  ``line`` is the 1-based
    physical line where the record starts, or ``None`` for column-wide
    issues.

Type inference
--------------
Each non-null cell (after stripping whitespace) is classified as ``int``,
``float``, ``bool`` (``true``/``false``/``yes``/``no``, any case),
``iso_date`` (a valid ``YYYY-MM-DD`` date) or ``string``.  Empty cells,
missing cells of short rows and the markers in :data:`NULL_MARKERS` are
nulls.  A column takes the type that the most cells conform to, where ``int``
cells also conform to ``float``; ties go to the more specific type and a
column without values is ``string``.  ``min``/``max`` are computed over the
conforming cells (strings compare lexicographically) and ``distinct_count``
counts distinct non-null values.

Anomaly kinds
-------------
``duplicate_header``
    A header name repeats an earlier one; reported on the header line.
``ragged_row``
    A record has a different number of cells than the header.
``type_drift``
    A non-null cell does not conform to its column's inferred type.
``high_null``
    A column's null rate exceeds ``null_threshold``.

Only the standard library is used and results are fully deterministic.
"""

import csv
import io
import math
import re
from datetime import date

__all__ = ["NULL_MARKERS", "TYPES", "profile_csv"]

TYPES = ("int", "float", "bool", "iso_date", "string")
NULL_MARKERS = frozenset({"", "na", "n/a", "null", "none"})

_CANDIDATE_DELIMITERS = ",;\t|"
_SNIFF_LINES = 50
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_BOOLS = {"true": True, "yes": True, "false": False, "no": False}
_KIND_ORDER = {"duplicate_header": 0, "ragged_row": 1, "type_drift": 2, "high_null": 3}


def _is_null(value: str) -> bool:
    return value.lower() in NULL_MARKERS


def _classify(value: str) -> str:
    """Return the most specific type of a stripped, non-null cell."""
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value) and math.isfinite(float(value)):
        return "float"
    if value.lower() in _BOOLS:
        return "bool"
    if _DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _conforms(kind: str, column_type: str) -> bool:
    return kind == column_type or (kind == "int" and column_type == "float")


def _convert(value: str, column_type: str) -> object:
    """Convert a conforming cell to a comparable, JSON-serializable value."""
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return _BOOLS[value.lower()]
    return value


def _infer_type(kinds: list[str]) -> str:
    if not kinds:
        return "string"
    support = {t: sum(_conforms(k, t) for k in kinds) for t in TYPES}
    return max(TYPES, key=lambda t: (support[t], -TYPES.index(t)))


def _sniff_delimiter(text: str) -> str:
    sample = "\n".join(text.splitlines()[:_SNIFF_LINES])
    try:
        return csv.Sniffer().sniff(sample, delimiters=_CANDIDATE_DELIMITERS).delimiter
    except csv.Error:
        return ","


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return non-blank records paired with their 1-based starting line."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    next_line = 1
    for row in reader:
        if any(cell.strip() for cell in row):
            records.append((next_line, row))
        next_line = reader.line_num + 1
    return records


def _profile_column(
    index: int,
    name: str,
    cells: list[tuple[int, str]],
    row_count: int,
    null_threshold: float,
    anomalies: list[dict],
) -> dict:
    values = [(line, cell.strip()) for line, cell in cells]
    present = [(line, value) for line, value in values if not _is_null(value)]
    kinds = [_classify(value) for _, value in present]
    column_type = _infer_type(kinds)

    bounds = []
    for (line, value), kind in zip(present, kinds):
        if _conforms(kind, column_type):
            bounds.append(_convert(value, column_type))
        else:
            anomalies.append(
                {
                    "kind": "type_drift",
                    "line": line,
                    "column": name,
                    "column_index": index,
                    "expected": column_type,
                    "found": kind,
                    "value": value,
                }
            )

    null_count = row_count - len(present)
    null_rate = round(null_count / row_count, 6) if row_count else 0.0
    if null_rate > null_threshold:
        anomalies.append(
            {
                "kind": "high_null",
                "line": None,
                "column": name,
                "column_index": index,
                "null_rate": null_rate,
                "threshold": null_threshold,
            }
        )
    return {
        "index": index,
        "name": name,
        "type": column_type,
        "null_count": null_count,
        "null_rate": null_rate,
        "distinct_count": len({value for _, value in present}),
        "min": min(bounds) if bounds else None,
        "max": max(bounds) if bounds else None,
    }


def _anomaly_key(anomaly: dict) -> tuple:
    line = anomaly["line"]
    return (
        line is None,
        line or 0,
        anomaly.get("column_index", -1),
        _KIND_ORDER[anomaly["kind"]],
    )


def profile_csv(text: str, *, delimiter: str | None = None, null_threshold: float = 0.5) -> dict:
    """Profile ``text`` and return the report described in the module docstring."""
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    records = _read_records(text, delimiter)
    report = {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "row_count": 0,
        "columns": [],
        "anomalies": [],
    }
    if not records:
        return report

    header_line, header = records[0]
    names = [cell.strip() for cell in header]
    rows = records[1:]
    anomalies: list[dict] = []

    first_seen: dict[str, int] = {}
    for index, name in enumerate(names):
        if name in first_seen:
            anomalies.append(
                {
                    "kind": "duplicate_header",
                    "line": header_line,
                    "column": name,
                    "column_index": index,
                    "first_index": first_seen[name],
                }
            )
        else:
            first_seen[name] = index

    for line, row in rows:
        if len(row) != len(names):
            anomalies.append(
                {"kind": "ragged_row", "line": line, "expected": len(names), "found": len(row)}
            )

    columns = []
    for index, name in enumerate(names):
        cells = [(line, row[index] if index < len(row) else "") for line, row in rows]
        columns.append(_profile_column(index, name, cells, len(rows), null_threshold, anomalies))

    report["row_count"] = len(rows)
    report["columns"] = columns
    report["anomalies"] = sorted(anomalies, key=_anomaly_key)
    return report
