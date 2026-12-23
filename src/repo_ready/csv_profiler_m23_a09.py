"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` reads CSV text with the standard :mod:`csv` module.  The
delimiter is sniffed from ``,``, ``;``, tab and ``|`` (falling back to ``,``)
unless one is given explicitly.  The first non-blank record is the header;
blank lines are skipped but still count towards line numbers.

Value types
-----------
Each stripped cell is classified as exactly one of:

``null``
    Empty, or one of ``na``, ``n/a``, ``null``, ``none`` (case-insensitive).
``bool``
    ``true``, ``false``, ``yes`` or ``no`` (case-insensitive).
``int``
    An optionally signed run of decimal digits.
``float``
    A finite decimal number with a fraction and/or exponent.
``iso_date``
    A valid calendar date written as ``YYYY-MM-DD``.
``string``
    Anything else.

A column's type is its most common non-null value type, where ``int`` values
count towards ``float`` once the column holds any float.  Ties are broken in
the order ``int``, ``float``, ``bool``, ``iso_date``, ``string``; a column
with no non-null values is ``string``.  ``min`` and ``max`` are taken over the
values that match the column type (numbers numerically, booleans as
``False < True``, dates and strings lexicographically).

Anomalies
---------
``duplicate_header``
    A header name used by more than one column (``line`` is the header line).
``ragged_row``
    A record whose field count differs from the header.  Missing cells count
    as nulls and extra cells are ignored.
``type_drift``
    A non-null cell whose type does not match its column type.
``high_null``
    A column whose null rate is at least ``null_threshold``; ``lines`` lists
    the records holding the nulls.

Line numbers are 1-based physical lines where the record starts, so quoted
fields spanning several lines are handled.  The report is a plain dict of
JSON-serializable values; columns are in header order and anomalies are
sorted by kind, line and column index, so output is fully deterministic.
"""

import csv
import io
import re
from collections import Counter
from datetime import date

__all__ = ["NULL_TOKENS", "TYPES", "profile_csv"]

TYPES = ("int", "float", "bool", "iso_date", "string")
NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})

_BOM = chr(0xFEFF)
_SNIFF_DELIMITERS = ",;\t|"
_BOOL_VALUES = {"true": True, "yes": True, "false": False, "no": False}
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_KIND_ORDER = {"duplicate_header": 0, "ragged_row": 1, "type_drift": 2, "high_null": 3}


def _classify(value: str) -> str:
    """Return the value type of a stripped cell (``null`` or one of TYPES)."""
    lowered = value.lower()
    if lowered in NULL_TOKENS:
        return "null"
    if lowered in _BOOL_VALUES:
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


def _convert(value: str, column_type: str) -> object:
    """Convert a stripped cell to the comparable value used for min/max."""
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return _BOOL_VALUES[value.lower()]
    return value


def _column_type(type_counts: Counter) -> str:
    scores = {name: type_counts[name] for name in TYPES}
    if scores["float"]:
        scores["float"] += scores["int"]
        scores["int"] = 0
    best = max(TYPES, key=lambda name: (scores[name], -TYPES.index(name)))
    return best if scores[best] else "string"


def _accepts(column_type: str, value_type: str) -> bool:
    if column_type == "float":
        return value_type in ("int", "float")
    return value_type == column_type


def _sniff_delimiter(text: str) -> str:
    try:
        return csv.Sniffer().sniff(text[:65536], delimiters=_SNIFF_DELIMITERS).delimiter
    except csv.Error:
        return ","


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    last_line = 0
    for fields in reader:
        start_line = last_line + 1
        last_line = reader.line_num
        if fields:
            records.append((start_line, fields))
    return records


def profile_csv(
    text: str, *, delimiter: str | None = None, null_threshold: float = 0.5
) -> dict:
    """Profile CSV ``text`` and return a deterministic JSON-serializable report.

    The report has ``dialect`` (``delimiter``, ``header_line``), ``row_count``
    (data records), ``columns`` (one dict per header column, in order) and
    ``anomalies``.
    """
    text = text.removeprefix(_BOM)
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    records = _read_records(text, delimiter)
    report = {
        "dialect": {"delimiter": delimiter, "header_line": None},
        "row_count": 0,
        "columns": [],
        "anomalies": [],
    }
    if not records:
        return report

    header_line, header = records[0]
    rows = records[1:]
    names = [name.strip() for name in header]
    width = len(names)
    anomalies = []

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(names):
        positions.setdefault(name, []).append(index)
    for name, indices in positions.items():
        if len(indices) > 1:
            anomalies.append(
                {"kind": "duplicate_header", "line": header_line, "column": name, "indices": indices}
            )

    cells: list[list[tuple[int, str, str]]] = [[] for _ in range(width)]
    null_lines: list[list[int]] = [[] for _ in range(width)]
    for line, fields in rows:
        if len(fields) != width:
            anomalies.append(
                {"kind": "ragged_row", "line": line, "expected": width, "actual": len(fields)}
            )
        for index in range(width):
            value = fields[index].strip() if index < len(fields) else ""
            value_type = _classify(value)
            if value_type == "null":
                null_lines[index].append(line)
            else:
                cells[index].append((line, value, value_type))

    columns = []
    for index, name in enumerate(names):
        type_counts = Counter(value_type for _, _, value_type in cells[index])
        column_type = _column_type(type_counts)
        matching = []
        for line, value, value_type in cells[index]:
            if _accepts(column_type, value_type):
                matching.append(_convert(value, column_type))
            else:
                anomalies.append(
                    {
                        "kind": "type_drift",
                        "line": line,
                        "column": name,
                        "index": index,
                        "expected": column_type,
                        "actual": value_type,
                        "value": value,
                    }
                )
        null_count = len(null_lines[index])
        null_rate = round(null_count / len(rows), 6) if rows else 0.0
        if rows and null_rate >= null_threshold:
            anomalies.append(
                {
                    "kind": "high_null",
                    "column": name,
                    "index": index,
                    "null_rate": null_rate,
                    "lines": null_lines[index],
                }
            )
        columns.append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "type_counts": {t: type_counts[t] for t in TYPES if type_counts[t]},
                "non_null_count": len(cells[index]),
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({value for _, value, _ in cells[index]}),
                "min": min(matching) if matching else None,
                "max": max(matching) if matching else None,
            }
        )

    anomalies.sort(
        key=lambda a: (
            _KIND_ORDER[a["kind"]],
            a.get("line") or 0,
            a.get("index", -1),
            a.get("column") or "",
        )
    )
    report["dialect"]["header_line"] = header_line
    report["row_count"] = len(rows)
    report["columns"] = columns
    report["anomalies"] = anomalies
    return report
