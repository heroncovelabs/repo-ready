"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard :mod:`csv` module.  The
first non-blank record is the header; every later non-blank record is a data
row.  Blank lines are skipped but still counted, so every reported line number
is the exact 1-based physical line on which a record starts (a quoted field
spanning several lines does not shift later line numbers).

Dialect
-------
Unless ``delimiter`` is given, the delimiter is sniffed from the text among
``,``, ``;``, tab and ``|`` and falls back to ``,``.  The quote character is
always ``"``.

Cell types
----------
Cells are stripped of surrounding whitespace.  A cell whose lower-cased value
is one of :data:`NULL_TOKENS` is null; missing cells of short rows are null
too.  Every other cell is classified as the first matching type of:

``int``       optional sign followed by digits (``-12``)
``float``     decimal or exponent notation (``3.5``, ``1e-3``)
``bool``      ``true`` or ``false`` in any case
``iso_date``  a valid calendar date written ``YYYY-MM-DD``
``string``    anything else

Column profile
--------------
Non-null cells are counted per type; when a column mixes ``int`` and
``float`` cells the ``int`` cells count as ``float``.  The most frequent type
is the column's *dominant* type (ties go to the earlier type in
:data:`TYPES`).  The column type is the dominant type when every non-null cell
conforms to it, otherwise ``string``.  ``min``/``max`` are computed over the
non-null values converted to the column type (numbers, booleans, ISO date
strings or plain strings); they are ``None`` for a column without values.
``distinct_count`` counts distinct non-null stripped values and ``null_rate``
is ``null_count / row_count`` rounded to six decimals (``0.0`` without rows).

Anomalies
---------
``ragged_rows``
    Data rows whose field count differs from the header's.
``duplicate_headers``
    Header names (stripped) used by more than one column.
``high_null_columns``
    Columns whose ``null_rate`` is at least ``high_null_threshold``; the
    lines holding the null cells are listed.
``type_drift``
    Non-null cells that do not conform to their column's dominant type.
    Columns whose dominant type is ``string`` never drift.

The report contains only dicts, lists, strings, numbers, booleans and
``None``; columns appear in header order and anomaly lists are sorted, so the
result is deterministic and JSON-serializable.
"""

import csv
import io
import re
from collections import Counter
from datetime import date

__all__ = ["NULL_TOKENS", "TYPES", "profile_csv"]

TYPES = ("int", "float", "bool", "iso_date", "string")
NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})

_SNIFF_DELIMITERS = ",;\t|"
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _is_null(value: str) -> bool:
    return value.lower() in NULL_TOKENS


def _classify(value: str) -> str:
    """Return the type name of a non-null, stripped cell value."""
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value):
        return "float"
    if value.lower() in ("true", "false"):
        return "bool"
    if _DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _conforms(kind: str, expected: str) -> bool:
    return kind == expected or expected == "string" or (kind == "int" and expected == "float")


def _convert(value: str, column_type: str) -> int | float | bool | str:
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return value.lower() == "true"
    return value


def _sniff_delimiter(text: str) -> str:
    try:
        return csv.Sniffer().sniff(text[:8192], delimiters=_SNIFF_DELIMITERS).delimiter
    except csv.Error:
        return ","


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, quotechar='"')
    records = []
    previous_end = 0
    for fields in reader:
        start = previous_end + 1
        previous_end = reader.line_num
        if fields and any(field.strip() for field in fields):
            records.append((start, fields))
    return records


def _dominant_type(counts: Counter) -> str | None:
    if counts["int"] and counts["float"]:
        counts["float"] += counts.pop("int")
    present = [kind for kind in TYPES if counts[kind]]
    if not present:
        return None
    return max(present, key=lambda kind: (counts[kind], -TYPES.index(kind)))


def _profile_column(index: int, name: str, cells: list[tuple[int, str]], row_count: int) -> tuple[dict, list[int], list[dict]]:
    """Profile one column given its ``(line, stripped value)`` cells."""
    null_lines = [line for line, value in cells if _is_null(value)]
    values = [(line, value, _classify(value)) for line, value in cells if not _is_null(value)]

    dominant = _dominant_type(Counter(kind for _, _, kind in values))
    drift = [
        {"line": line, "column": index, "name": name, "expected": dominant, "actual": kind, "value": value}
        for line, value, kind in values
        if not _conforms(kind, dominant)
    ]
    column_type = "string" if dominant is None or drift else dominant

    converted = [_convert(value, column_type) for _, value, _ in values]
    profile = {
        "index": index,
        "name": name,
        "type": column_type,
        "null_count": len(null_lines),
        "null_rate": round(len(null_lines) / row_count, 6) if row_count else 0.0,
        "distinct_count": len({value for _, value, _ in values}),
        "min": min(converted) if converted else None,
        "max": max(converted) if converted else None,
    }
    return profile, null_lines, drift


def profile_csv(text: str, *, delimiter: str | None = None, high_null_threshold: float = 0.5) -> dict:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report."""
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    records = _read_records(text, delimiter)

    report = {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header": [],
        "row_count": 0,
        "columns": [],
        "anomalies": {"ragged_rows": [], "duplicate_headers": [], "high_null_columns": [], "type_drift": []},
    }
    if not records:
        return report

    header_line, raw_header = records[0]
    header = [name.strip() for name in raw_header]
    rows = records[1:]
    anomalies = report["anomalies"]
    report["header"] = header
    report["row_count"] = len(rows)

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header):
        positions.setdefault(name, []).append(index)
    anomalies["duplicate_headers"] = [
        {"name": name, "columns": indexes, "line": header_line}
        for name, indexes in positions.items()
        if len(indexes) > 1
    ]

    anomalies["ragged_rows"] = [
        {"line": line, "expected": len(header), "actual": len(fields)}
        for line, fields in rows
        if len(fields) != len(header)
    ]

    drift = []
    for index, name in enumerate(header):
        cells = [(line, fields[index].strip() if index < len(fields) else "") for line, fields in rows]
        profile, null_lines, column_drift = _profile_column(index, name, cells, len(rows))
        report["columns"].append(profile)
        drift.extend(column_drift)
        if rows and profile["null_rate"] >= high_null_threshold:
            anomalies["high_null_columns"].append(
                {"column": index, "name": name, "null_rate": profile["null_rate"], "lines": null_lines}
            )
    anomalies["type_drift"] = sorted(drift, key=lambda item: (item["line"], item["column"]))
    return report
