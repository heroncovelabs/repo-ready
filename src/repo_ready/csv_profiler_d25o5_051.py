"""Profile CSV text and detect data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard :mod:`csv` module and
returns a JSON-serializable report describing the dialect, every column and
the anomalies found.  The first non-blank record is the header; blank lines
are skipped everywhere.

Dialect
-------
Unless ``delimiter`` is given, each candidate in :data:`DELIMITERS` is tried
on the header and the one that splits it into the most fields wins; ties go
to the earlier candidate.  The quote character is always ``"``.

Values
------
Cells are stripped of surrounding whitespace.  A cell is null when it is
empty or matches one of :data:`NULL_TOKENS` (case-insensitive).  Every other
cell is classified as exactly one of:

``int``       optional sign followed by digits, e.g. ``-42``.
``float``     decimal or exponent notation, e.g. ``3.5``, ``.5``, ``1e3``.
``bool``      ``true``/``false``/``yes``/``no`` (case-insensitive).
``iso_date``  a valid calendar date written as ``YYYY-MM-DD``.
``string``    anything else.

Columns
-------
A column's ``type`` is its dominant value type: the type held by most
non-null cells, where ``int`` cells count towards ``float`` once the column
holds any ``float`` cell.  Ties go to the earlier type in :data:`TYPES`; a
column without non-null cells is ``string``.  ``min`` and ``max`` are taken
over the cells conforming to that type (numbers for ``int``/``float``,
booleans for ``bool``, ISO strings for ``iso_date`` and ``string``) and are
``None`` when there are none.  ``null_rate`` is the share of data rows whose
cell is null, rounded to six decimals; cells missing from short rows count
as null.  ``distinct_count`` counts distinct non-null stripped values.

Anomalies
---------
Every anomaly is a dict with ``kind``, 1-based physical ``line`` (where the
record starts), ``column`` (header name or ``None``) and ``message``:

``duplicate_header``  a header name repeats an earlier one; reported on the
                      header line for each repeat.
``ragged_row``        a data row has a different field count than the header.
``type_drift``        a non-null cell does not conform to its column's type.
                      ``string`` columns accept every value.
``high_null``         a column's ``null_rate`` exceeds ``null_threshold``;
                      reported on the header line, with ``null_lines``
                      listing the lines of the null cells.

Columns are listed in header order and anomalies are sorted by line, kind
(in the order above) and column position, so reports are deterministic.
"""

import csv
import io
import re
from collections import Counter
from datetime import date

__all__ = ["DELIMITERS", "NULL_TOKENS", "TYPES", "profile_csv"]

DELIMITERS = (",", "\t", ";", "|")
NULL_TOKENS = frozenset({"na", "n/a", "nan", "null", "none"})
TYPES = ("int", "float", "bool", "iso_date", "string")

_ANOMALY_ORDER = ("duplicate_header", "ragged_row", "type_drift", "high_null")
_BOOL_VALUES = {"true": True, "yes": True, "false": False, "no": False}
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _classify(value: str) -> str | None:
    """Return the type of a stripped cell, or ``None`` when it is null."""
    if not value or value.lower() in NULL_TOKENS:
        return None
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value):
        return "float"
    if value.lower() in _BOOL_VALUES:
        return "bool"
    if _DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _convert(value: str, kind: str) -> object:
    """Convert a cell conforming to ``kind`` into its comparable value."""
    if kind == "int":
        return int(value)
    if kind == "float":
        return float(value)
    if kind == "bool":
        return _BOOL_VALUES[value.lower()]
    return value


def _conforms(value_type: str, column_type: str) -> bool:
    return (
        value_type == column_type
        or column_type == "string"
        or (column_type == "float" and value_type == "int")
    )


def _dominant_type(type_counts: Counter) -> str:
    counts = Counter(type_counts)
    if counts["float"]:
        counts["float"] += counts.pop("int", 0)
    if not any(counts.values()):
        return "string"
    return max(TYPES, key=lambda kind: (counts[kind], -TYPES.index(kind)))


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    previous_line = 0
    for row in reader:
        start_line = previous_line + 1
        previous_line = reader.line_num
        if row:
            records.append((start_line, row))
    return records


def _detect_delimiter(text: str) -> str:
    def header_width(candidate: str) -> int:
        reader = csv.reader(io.StringIO(text, newline=""), delimiter=candidate)
        return len(next((row for row in reader if row), []))

    return max(DELIMITERS, key=lambda c: (header_width(c), -DELIMITERS.index(c)))


def _anomaly(kind: str, line: int, column: str | None, message: str) -> dict:
    return {"kind": kind, "line": line, "column": column, "message": message}


def profile_csv(
    text: str, *, delimiter: str | None = None, null_threshold: float = 0.5
) -> dict:
    """Profile CSV ``text`` and return a JSON-serializable report.

    The report holds ``dialect``, ``header_line`` (``None`` for empty input),
    ``row_count``, ``columns`` and ``anomalies``.
    """
    if delimiter is None:
        delimiter = _detect_delimiter(text)
    report: dict = {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "anomalies": [],
    }
    records = _read_records(text, delimiter)
    if not records:
        return report

    header_line, header = records[0]
    names = [name.strip() for name in header]
    rows = records[1:]
    width = len(names)
    anomalies: list[tuple[int, dict]] = []

    seen: set[str] = set()
    for position, name in enumerate(names):
        if name in seen:
            message = f"header name {name!r} is repeated at column {position + 1}"
            anomalies.append(
                (position, _anomaly("duplicate_header", header_line, name, message))
            )
        seen.add(name)

    for line, row in rows:
        if len(row) != width:
            message = f"expected {width} fields, found {len(row)}"
            anomalies.append((-1, _anomaly("ragged_row", line, None, message)))

    columns = []
    for position, name in enumerate(names):
        cells = []
        null_lines = []
        for line, row in rows:
            value = row[position].strip() if position < len(row) else ""
            value_type = _classify(value)
            if value_type is None:
                null_lines.append(line)
            else:
                cells.append((line, value, value_type))

        column_type = _dominant_type(Counter(kind for _, _, kind in cells))
        conforming = []
        for line, value, value_type in cells:
            if _conforms(value_type, column_type):
                conforming.append(_convert(value, column_type))
            else:
                message = f"value {value!r} is {value_type}, expected {column_type}"
                anomalies.append(
                    (position, _anomaly("type_drift", line, name, message))
                )

        null_rate = round(len(null_lines) / len(rows), 6) if rows else 0.0
        if null_rate > null_threshold:
            message = f"null rate {null_rate} exceeds {null_threshold}"
            anomaly = _anomaly("high_null", header_line, name, message)
            anomaly["null_lines"] = null_lines
            anomalies.append((position, anomaly))

        columns.append(
            {
                "name": name,
                "position": position + 1,
                "type": column_type,
                "null_count": len(null_lines),
                "null_rate": null_rate,
                "distinct_count": len({value for _, value, _ in cells}),
                "min": min(conforming) if conforming else None,
                "max": max(conforming) if conforming else None,
            }
        )

    anomalies.sort(
        key=lambda item: (
            item[1]["line"],
            _ANOMALY_ORDER.index(item[1]["kind"]),
            item[0],
        )
    )
    report["header_line"] = header_line
    report["row_count"] = len(rows)
    report["columns"] = columns
    report["anomalies"] = [anomaly for _, anomaly in anomalies]
    return report
