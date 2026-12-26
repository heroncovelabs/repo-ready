"""Profile CSV text: dialect, per-column types, null rates and data-quality anomalies.

Pure standard library (:mod:`csv`, :mod:`datetime`, :mod:`re`).  The entry
point is :func:`profile_csv`, which takes CSV text and returns a plain,
JSON-serialisable ``dict``.  The report is deterministic: columns appear in
header order, and every list is built in a fixed order.

Line numbers are 1-based physical line numbers of the start of each record,
so a quoted field that spans several lines is reported at the line where its
record begins.  Blank lines are skipped but still counted.

Type inference
    Each non-null cell (a cell that is empty after stripping whitespace) is
    classified as ``bool`` (``true``/``false``, any case), ``int``, ``float``,
    ``iso_date`` (``YYYY-MM-DD`` that is a real calendar date) or ``string``.
    The column type is the most common kind among its non-null cells.  An
    ``int`` cell counts as ``float`` once the column holds a float cell.  A
    tie is resolved in favour of ``string``, otherwise by the order above.  A
    column with no non-null cells is typed ``string``.

    Every other non-null cell is *type drift* and is reported with its line,
    however short the column.

Anomalies
    * ragged rows: records whose field count differs from the header.  They
      are reported and excluded from column statistics and drift checks;
    * duplicate header names;
    * high-null columns: null rate at or above ``high_null_threshold``;
    * type drift: one entry per drifting cell.

Dialect
    The field delimiter is taken from ``delimiter`` when given.  Otherwise
    :class:`csv.Sniffer` picks one of ``, ; TAB |`` and falls back to ``,``.
"""

from __future__ import annotations

import csv
import datetime as _dt
import io
import re
from collections import Counter
from typing import Any

__all__ = ["profile_csv", "TYPE_ORDER"]

TYPE_ORDER = ("bool", "int", "float", "iso_date", "string")

_INT_RE = re.compile(r"[+-]?\d+\Z")
_FLOAT_RE = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?\Z")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}\Z")
_SNIFF_DELIMITERS = ",;\t|"


def _classify(value: str) -> str:
    """Return the kind of one stripped, non-null cell."""
    lowered = value.lower()
    if lowered in ("true", "false"):
        return "bool"
    if _INT_RE.match(value):
        return "int"
    if _FLOAT_RE.match(value):
        return "float"
    if _DATE_RE.match(value):
        try:
            _dt.date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _sniff_delimiter(text: str) -> str:
    """Pick the field delimiter, falling back to a comma."""
    sample = text[:4096]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=_SNIFF_DELIMITERS)
    except csv.Error:
        return ","
    return dialect.delimiter


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records: list[tuple[int, list[str]]] = []
    while True:
        start = reader.line_num + 1
        try:
            fields = next(reader)
        except StopIteration:
            break
        if not fields:
            continue
        records.append((start, fields))
    return records


def _dominant_type(kinds: Counter) -> str:
    """Choose the column type from kind counts (``int`` already folded into ``float``)."""
    if not kinds:
        return "string"
    best = max(kinds.values())
    tied = [kind for kind in TYPE_ORDER if kinds.get(kind, 0) == best]
    if "string" in tied:
        return "string"
    return tied[0]


def _to_number(kind: str, value: str) -> int | float:
    return int(value) if kind == "int" else float(value)


def _profile_column(
    index: int,
    name: str,
    cells: list[tuple[int, str]],
    row_count: int,
    high_null_threshold: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Return ``(column_report, drift_entries)`` for one column.

    ``cells`` holds ``(line, raw_value)`` for each well-formed data row.
    """
    stripped = [(line, value.strip()) for line, value in cells]
    non_null = [(line, value) for line, value in stripped if value != ""]
    kinds_of = [(line, value, _classify(value)) for line, value in non_null]

    counts: Counter = Counter(kind for _, _, kind in kinds_of)
    if counts.get("float"):
        counts["float"] += counts.pop("int", 0)
    dominant = _dominant_type(counts)

    def conforms(kind: str) -> bool:
        if kind == dominant:
            return True
        return dominant == "float" and kind == "int"

    drift = []
    conforming_values = []
    for line, value, kind in kinds_of:
        if conforms(kind):
            conforming_values.append((kind, value))
        else:
            drift.append(
                {
                    "line": line,
                    "column": name,
                    "value": value,
                    "expected": dominant,
                    "observed": kind,
                }
            )

    minimum: Any = None
    maximum: Any = None
    if dominant in ("int", "float") and conforming_values:
        numbers = [_to_number(kind, value) for kind, value in conforming_values]
        minimum, maximum = min(numbers), max(numbers)
    elif dominant == "iso_date" and conforming_values:
        dates = [value for _, value in conforming_values]
        minimum, maximum = min(dates), max(dates)

    null_count = len(stripped) - len(non_null)
    null_rate = round(null_count / row_count, 6) if row_count else 0.0
    report = {
        "index": index,
        "name": name,
        "type": dominant,
        "null_count": null_count,
        "null_rate": null_rate,
        "high_null": row_count > 0 and null_rate >= high_null_threshold,
        "distinct_count": len({value for _, value in non_null}),
        "min": minimum,
        "max": maximum,
        "drift_count": len(drift),
    }
    return report, drift


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = 0.5,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic, JSON-serialisable report.

    The first non-blank record is the header.  Keys of the report:

    ``dialect``
        ``{"delimiter": str, "quotechar": '"'}``.
    ``row_count``
        Number of well-formed data rows (non-blank, matching the header width).
    ``columns``
        One entry per header column, in header order, with ``index`` (0-based),
        ``name``, ``type``, ``null_count``, ``null_rate``, ``high_null``,
        ``distinct_count``, ``min``, ``max`` and ``drift_count``.
    ``ragged_rows``
        ``{"line", "expected", "actual"}`` for each record whose width differs
        from the header.
    ``duplicate_headers``
        ``{"name", "indices", "line"}`` for each header name that occurs more
        than once (``line`` is always 1; ``indices`` are 0-based).
    ``high_null_columns``
        Names of columns flagged ``high_null``.
    ``type_drift``
        ``{"line", "column", "value", "expected", "observed"}`` per drifting cell.

    Empty input yields an empty ``columns`` list and zero counts.
    """
    if not 0.0 <= high_null_threshold <= 1.0:
        raise ValueError("high_null_threshold must be between 0 and 1")
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    elif len(delimiter) != 1:
        raise ValueError("delimiter must be a single character")

    records = _read_records(text, delimiter)
    report: dict[str, Any] = {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "row_count": 0,
        "columns": [],
        "ragged_rows": [],
        "duplicate_headers": [],
        "high_null_columns": [],
        "type_drift": [],
    }
    if not records:
        return report

    _, header = records[0]
    width = len(header)

    seen: dict[str, list[int]] = {}
    for index, name in enumerate(header):
        seen.setdefault(name, []).append(index)
    report["duplicate_headers"] = [
        {"name": name, "indices": indices, "line": records[0][0]}
        for name, indices in seen.items()
        if len(indices) > 1
    ]

    data = records[1:]
    well_formed: list[tuple[int, list[str]]] = []
    for line, fields in data:
        if len(fields) != width:
            report["ragged_rows"].append(
                {"line": line, "expected": width, "actual": len(fields)}
            )
        else:
            well_formed.append((line, fields))
    report["row_count"] = len(well_formed)

    columns = []
    drift_entries: list[dict[str, Any]] = []
    for index, name in enumerate(header):
        cells = [(line, fields[index]) for line, fields in well_formed]
        column, drift = _profile_column(
            index, name, cells, len(well_formed), high_null_threshold
        )
        columns.append(column)
        drift_entries.extend(drift)

    report["columns"] = columns
    report["high_null_columns"] = [c["name"] for c in columns if c["high_null"]]
    report["type_drift"] = drift_entries
    return report
