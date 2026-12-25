"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard :mod:`csv` module and
returns a JSON-serializable report.  The first non-blank record is the
header; blank lines are ignored everywhere.

Dialect
-------
Unless ``delimiter`` is given, it is sniffed with :class:`csv.Sniffer`
among ``,``, ``;``, tab and ``|``; when sniffing fails a comma is used.

Column schema
-------------
Cells are stripped of surrounding whitespace.  A cell is null when it is
empty or one of ``na``, ``n/a``, ``null`` or ``none`` (case-insensitive);
cells missing from short rows count as null too.  Every other cell is
classified as ``int``, ``float``, ``bool`` (``true``/``false``),
``iso_date`` (a valid ``YYYY-MM-DD`` date) or ``string``.

A column whose non-null cells are only ints and floats is ``float``.
Otherwise its type is the most frequent cell kind, ties broken in the order
``int``, ``float``, ``bool``, ``iso_date``, ``string``.  A column without
any non-null cell is ``string``.  ``min``/``max`` are taken over the cells
that conform to the column type (ints conform to ``float``, everything
conforms to ``string``) and are ``None`` when there are none.

Anomalies
---------
``ragged_row``
    A data record whose field count differs from the header's.
``duplicate_header``
    A header name used by more than one column; ``positions`` lists the
    1-based column indexes.
``high_null``
    A column whose null rate exceeds ``null_threshold``; ``null_lines``
    lists the lines of its null cells.
``type_drift``
    A non-null cell that does not conform to its column type.

Every anomaly has ``kind``, a 1-based ``line``, ``column`` (the header name
or ``None``) and ``message``.  A record's line is the line it starts on;
header-level anomalies (``duplicate_header``, ``high_null``) point at the
header line.  Columns are listed in header order and anomalies are sorted by
line, kind and column index, so reports are fully deterministic.
"""

import csv
import io
import re
from datetime import date

__all__ = ["NULL_TOKENS", "TYPES", "profile_csv"]

NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})
TYPES = ("int", "float", "bool", "iso_date", "string")

_SNIFF_DELIMITERS = ",;\t|"
_SNIFF_SAMPLE_CHARS = 65536
_KIND_ORDER = ("ragged_row", "duplicate_header", "high_null", "type_drift")
_INT_RE = re.compile(r"[+-]?[0-9]+")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+\.[0-9]*|\.[0-9]+|[0-9]+)(?:[eE][+-]?[0-9]+)?")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


def _is_null(value: str) -> bool:
    return value.lower() in NULL_TOKENS


def _classify(value: str) -> str:
    """Return the type of a stripped, non-null cell value."""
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


def _conforms(kind: str, column_type: str) -> bool:
    return kind == column_type or column_type == "string" or (kind, column_type) == ("int", "float")


def _convert(value: str, column_type: str) -> int | float | bool | str:
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return value.lower() == "true"
    return value


def _column_type(kinds: list[str]) -> str:
    present = set(kinds)
    if not present:
        return "string"
    if present == {"int", "float"}:
        return "float"
    return max(TYPES, key=lambda kind: (kinds.count(kind), -TYPES.index(kind)))


def _sniff_delimiter(text: str) -> str:
    try:
        return csv.Sniffer().sniff(text[:_SNIFF_SAMPLE_CHARS], delimiters=_SNIFF_DELIMITERS).delimiter
    except csv.Error:
        return ","


def _records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    next_line = 1
    for fields in reader:
        if fields:
            records.append((next_line, fields))
        next_line = reader.line_num + 1
    return records


def profile_csv(text: str, *, delimiter: str | None = None, null_threshold: float = 0.5) -> dict:
    """Profile CSV ``text`` and return a JSON-serializable report."""
    text = text.removeprefix("\N{BYTE ORDER MARK}")
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    records = _records(text, delimiter)
    report: dict = {
        "dialect": {"delimiter": delimiter},
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "anomalies": [],
    }
    if not records:
        return report

    header_line, raw_header = records[0]
    header = [name.strip() for name in raw_header]
    rows = records[1:]
    report["header_line"] = header_line
    report["row_count"] = len(rows)
    # Sort key per anomaly: (line, kind order, column index).
    keyed: list[tuple[tuple[int, int, int], dict]] = []

    def add(kind: str, line: int, column_index: int, column: str | None, message: str, **extra: object) -> None:
        anomaly = {"kind": kind, "line": line, "column": column, "message": message, **extra}
        keyed.append(((line, _KIND_ORDER.index(kind), column_index), anomaly))

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header, start=1):
        positions.setdefault(name, []).append(index)
    for name, indexes in positions.items():
        if len(indexes) > 1:
            add(
                "duplicate_header",
                header_line,
                indexes[0],
                name,
                f"header {name!r} appears {len(indexes)} times",
                positions=indexes,
            )

    for line, fields in rows:
        if len(fields) != len(header):
            add(
                "ragged_row",
                line,
                0,
                None,
                f"expected {len(header)} fields, found {len(fields)}",
                expected=len(header),
                found=len(fields),
            )

    for index, name in enumerate(header, start=1):
        null_lines = []
        cells = []  # (line, value, kind) for non-null cells
        for line, fields in rows:
            value = fields[index - 1].strip() if index <= len(fields) else ""
            if _is_null(value):
                null_lines.append(line)
            else:
                cells.append((line, value, _classify(value)))

        column_type = _column_type([kind for _, _, kind in cells])
        bounds = [_convert(value, column_type) for _, value, kind in cells if _conforms(kind, column_type)]
        null_rate = round(len(null_lines) / len(rows), 6) if rows else 0.0
        report["columns"].append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "null_count": len(null_lines),
                "null_rate": null_rate,
                "distinct_count": len({value for _, value, _ in cells}),
                "min": min(bounds) if bounds else None,
                "max": max(bounds) if bounds else None,
            }
        )

        if null_rate > null_threshold:
            add(
                "high_null",
                header_line,
                index,
                name,
                f"column {name!r} null rate {null_rate} exceeds {null_threshold}",
                null_rate=null_rate,
                null_lines=null_lines,
            )
        for line, value, kind in cells:
            if not _conforms(kind, column_type):
                add(
                    "type_drift",
                    line,
                    index,
                    name,
                    f"column {name!r} expected {column_type}, found {kind} {value!r}",
                    expected=column_type,
                    found=kind,
                    value=value,
                )

    keyed.sort(key=lambda item: item[0])
    report["anomalies"] = [anomaly for _, anomaly in keyed]
    return report
