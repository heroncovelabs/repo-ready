"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard :mod:`csv` module.  The
first non-blank record is the header; blank lines are ignored everywhere.

Dialect
-------
Unless a ``delimiter`` is given, it is sniffed from ``,``, ``;``, tab and
``|`` with :class:`csv.Sniffer`, falling back to ``,``.

Schema
------
Cells are stripped of surrounding whitespace.  A cell is *null* when it is
empty or one of ``null``, ``none``, ``na`` or ``n/a`` (case-insensitive);
cells missing from short rows are null too.  Every other cell is classified
as ``int``, ``float``, ``bool`` (``true``/``false``), ``iso_date``
(``YYYY-MM-DD``) or ``string``.

A column's type is the kind held by a strict majority of its non-null cells,
counting ``int`` cells as ``float`` when the column also holds floats.  A
column without a strict majority, or without any non-null cell, is a
``string`` column.  ``min`` and ``max`` are taken over the cells matching the
column type (numbers, booleans, ISO date strings or raw strings) and are
``None`` when there are none.  ``distinct_count`` counts distinct non-null
cell texts and ``null_rate`` is ``null_count / row_count`` rounded to six
places (``0.0`` without rows).

Anomalies
---------
``ragged_rows``
    Data rows whose cell count differs from the header's.
``duplicate_headers``
    Header names used by more than one column.
``high_null_columns``
    Columns whose ``null_rate`` is at least ``high_null_threshold``.
``type_drift``
    Non-null cells whose kind does not match a non-``string`` column type.

Line numbers are 1-based physical lines where the record starts, so quoted
fields spanning several lines are reported at their first line.  The report
is a plain dict of JSON-serializable values; columns keep header order and
every anomaly list is sorted, so equal input always yields an equal report.
"""

import csv
import io
import re
from collections import Counter
from datetime import date

__all__ = ["NULL_TOKENS", "TYPES", "profile_csv"]

TYPES = ("int", "float", "bool", "iso_date", "string")
NULL_TOKENS = frozenset({"", "null", "none", "na", "n/a"})

_CANDIDATE_DELIMITERS = ",;\t|"
_SNIFF_SAMPLE_CHARS = 65536
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _is_null(cell: str) -> bool:
    return cell.lower() in NULL_TOKENS


def _classify(cell: str) -> str:
    """Return the kind of a stripped, non-null cell."""
    if cell.lower() in ("true", "false"):
        return "bool"
    if _INT_RE.fullmatch(cell):
        return "int"
    if _FLOAT_RE.fullmatch(cell):
        return "float"
    if _DATE_RE.fullmatch(cell):
        try:
            date.fromisoformat(cell)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _convert(cell: str, column_type: str) -> object:
    """Convert a cell matching ``column_type`` to its comparable value."""
    if column_type == "int":
        return int(cell)
    if column_type == "float":
        return float(cell)
    if column_type == "bool":
        return cell.lower() == "true"
    return cell


def _matches(kind: str, column_type: str) -> bool:
    if column_type == "string":
        return True
    if column_type == "float":
        return kind in ("int", "float")
    return kind == column_type


def _infer_type(kinds: Counter) -> str:
    counts = Counter(kinds)
    if counts["float"]:
        counts["float"] += counts.pop("int", 0)
    total = sum(counts.values())
    for kind in TYPES:
        if counts[kind] * 2 > total:
            return kind
    return "string"


def _sniff_delimiter(text: str) -> str:
    try:
        dialect = csv.Sniffer().sniff(
            text[:_SNIFF_SAMPLE_CHARS], delimiters=_CANDIDATE_DELIMITERS
        )
    except csv.Error:
        return ","
    return dialect.delimiter


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, stripped_cells)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    start_line = 1
    for row in reader:
        if any(cell.strip() for cell in row):
            records.append((start_line, [cell.strip() for cell in row]))
        start_line = reader.line_num + 1
    return records


def _profile_column(
    index: int, name: str, cells: list[tuple[int, str]], row_count: int
) -> tuple[dict, list[dict]]:
    """Profile one column given its ``(line, cell)`` pairs."""
    values = [(line, cell) for line, cell in cells if not _is_null(cell)]
    kinds = [(line, cell, _classify(cell)) for line, cell in values]
    column_type = _infer_type(Counter(kind for _, _, kind in kinds))
    typed = [
        _convert(cell, column_type)
        for _, cell, kind in kinds
        if _matches(kind, column_type)
    ]
    null_count = row_count - len(values)
    profile = {
        "index": index,
        "name": name,
        "type": column_type,
        "null_count": null_count,
        "null_rate": round(null_count / row_count, 6) if row_count else 0.0,
        "distinct_count": len({cell for _, cell in values}),
        "min": min(typed) if typed else None,
        "max": max(typed) if typed else None,
    }
    drift = [
        {
            "line": line,
            "column": name,
            "index": index,
            "expected": column_type,
            "actual": kind,
            "value": cell,
        }
        for line, cell, kind in kinds
        if not _matches(kind, column_type)
    ]
    return profile, drift


def profile_csv(
    text: str, *, delimiter: str | None = None, high_null_threshold: float = 0.5
) -> dict:
    """Profile CSV ``text`` and return a deterministic JSON-serializable report."""
    text = text.removeprefix("\N{BYTE ORDER MARK}")
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    records = _read_records(text, delimiter)
    report = {
        "dialect": {"delimiter": delimiter, "header_line": None},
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

    header_line, header = records[0]
    rows = records[1:]
    anomalies = report["anomalies"]
    report["dialect"]["header_line"] = header_line
    report["row_count"] = len(rows)
    report["column_count"] = len(header)

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header):
        positions.setdefault(name, []).append(index)
    anomalies["duplicate_headers"] = [
        {"line": header_line, "name": name, "indexes": indexes}
        for name, indexes in positions.items()
        if len(indexes) > 1
    ]

    for line, row in rows:
        if len(row) != len(header):
            anomalies["ragged_rows"].append(
                {"line": line, "expected": len(header), "actual": len(row)}
            )

    drift = []
    for index, name in enumerate(header):
        cells = [(line, row[index] if index < len(row) else "") for line, row in rows]
        profile, column_drift = _profile_column(index, name, cells, len(rows))
        report["columns"].append(profile)
        drift.extend(column_drift)
        if rows and profile["null_rate"] >= high_null_threshold:
            anomalies["high_null_columns"].append(
                {"index": index, "name": name, "null_rate": profile["null_rate"]}
            )
    anomalies["type_drift"] = sorted(drift, key=lambda d: (d["line"], d["index"]))
    return report
