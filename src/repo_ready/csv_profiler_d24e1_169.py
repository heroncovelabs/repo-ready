"""Profile CSV text and detect data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard :mod:`csv` module and
returns a JSON-serializable report.

Dialect
-------
Unless a ``delimiter`` is given, the first non-blank record is parsed with each
of ``,``, ``;``, tab and ``|`` and the candidate yielding the most fields wins
(ties go to the earlier candidate).  That record is the header.  Blank and
whitespace-only lines are skipped but still counted for line numbers.

Values
------
Cells are stripped of surrounding whitespace.  An empty cell, or one equal to
``null``, ``none``, ``na`` or ``n/a`` (case-insensitive), is null.  Every other
cell has exactly one kind, tried in this order:

``bool``      ``true`` or ``false`` (case-insensitive)
``int``       optional sign followed by digits
``float``     decimal and/or exponent notation such as ``1.5``, ``.5``, ``1e3``
``iso_date``  a valid calendar date written ``YYYY-MM-DD``
``string``    anything else

Columns
-------
A column's type is its most common kind among non-null cells; ``int`` cells
count towards ``float`` when the column also holds floats, and ties go to the
earlier kind in :data:`TYPES`.  A column without non-null cells is ``string``.
``min`` and ``max`` are taken over cells conforming to the column type
(numbers for ``int``/``float``, booleans for ``bool``, ISO strings for
``iso_date`` and plain strings for ``string``) and are ``None`` when there are
none.  ``distinct_count`` counts distinct non-null stripped cells.  Cells
missing from short rows are null; extra cells in long rows are ignored.

Anomalies
---------
``duplicate_header``
    A header name repeats an earlier one; reported at each later position.
``ragged_row``
    A record's field count differs from the header's.
``high_null``
    A column's null rate exceeds ``null_threshold``; reported at the header.
``type_drift``
    A non-null cell does not conform to its column's type.

Every anomaly has ``kind``, 1-based ``line`` (the physical line where the
record starts, so quoted multi-line fields are handled), 1-based ``column``
(``None`` for row-level issues) and ``message``.  Anomalies are sorted by
line, column and kind; columns are listed in header order.
"""

import csv
import io
import re
from collections import Counter
from datetime import date

__all__ = ["CANDIDATE_DELIMITERS", "NULL_TOKENS", "TYPES", "profile_csv"]

CANDIDATE_DELIMITERS = (",", ";", "\t", "|")
NULL_TOKENS = frozenset({"", "null", "none", "na", "n/a"})
TYPES = ("int", "float", "bool", "iso_date", "string")

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _is_null(value: str) -> bool:
    return value.lower() in NULL_TOKENS


def _kind(value: str) -> str:
    """Return the kind of a stripped, non-null cell."""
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


def _conforms(kind: str, column_type: str) -> bool:
    return kind == column_type or (kind == "int" and column_type == "float")


def _column_type(kinds: list[str]) -> str:
    counts = Counter(kinds)
    if "float" in counts:
        counts["float"] += counts.pop("int", 0)
    if not counts:
        return "string"
    return max(TYPES, key=lambda kind: (counts[kind], -TYPES.index(kind)))


def _bound_value(value: str, column_type: str) -> object:
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return value.lower() == "true"
    return value


def _records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    start = 1
    for fields in reader:
        if len(fields) > 1 or (fields and fields[0].strip()):
            records.append((start, fields))
        start = reader.line_num + 1
    return records


def _detect_delimiter(text: str) -> str:
    def header_width(delimiter: str) -> int:
        records = _records(text, delimiter)
        return len(records[0][1]) if records else 0

    return max(
        CANDIDATE_DELIMITERS,
        key=lambda d: (header_width(d), -CANDIDATE_DELIMITERS.index(d)),
    )


def _anomaly(kind: str, line: int, column: int | None, message: str) -> dict:
    return {"kind": kind, "line": line, "column": column, "message": message}


def profile_csv(
    text: str, *, delimiter: str | None = None, null_threshold: float = 0.5
) -> dict:
    """Profile CSV ``text`` and return a deterministic report.

    The report has ``dialect``, ``header_line`` (``None`` for blank input),
    ``row_count``, ``columns`` in header order and sorted ``anomalies``.
    """
    if delimiter is None:
        delimiter = _detect_delimiter(text)
    records = _records(text, delimiter)
    report: dict = {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "anomalies": [],
    }
    if not records:
        return report

    header_line, header = records[0]
    rows = records[1:]
    width = len(header)
    names = [name.strip() for name in header]
    anomalies = []

    first_position: dict[str, int] = {}
    for position, name in enumerate(names, start=1):
        if name in first_position:
            anomalies.append(_anomaly(
                "duplicate_header", header_line, position,
                f"header {name!r} duplicates column {first_position[name]}",
            ))
        else:
            first_position[name] = position

    for line, fields in rows:
        if len(fields) != width:
            anomalies.append(_anomaly(
                "ragged_row", line, None,
                f"expected {width} fields, found {len(fields)}",
            ))

    columns = []
    for index, name in enumerate(names):
        cells = [
            (line, fields[index].strip() if index < len(fields) else "")
            for line, fields in rows
        ]
        values = [(line, value) for line, value in cells if not _is_null(value)]
        kinds = [_kind(value) for _, value in values]
        column_type = _column_type(kinds)
        null_count = len(cells) - len(values)
        null_rate = round(null_count / len(cells), 6) if cells else 0.0

        bounds = []
        for (line, value), kind in zip(values, kinds):
            if _conforms(kind, column_type):
                bounds.append(_bound_value(value, column_type))
            else:
                anomalies.append(_anomaly(
                    "type_drift", line, index + 1,
                    f"column {name!r} expects {column_type}, found {kind} {value!r}",
                ))
        if null_rate > null_threshold:
            anomalies.append(_anomaly(
                "high_null", header_line, index + 1,
                f"column {name!r} null rate {null_rate} exceeds {null_threshold}",
            ))

        columns.append({
            "position": index + 1,
            "name": name,
            "type": column_type,
            "null_count": null_count,
            "null_rate": null_rate,
            "distinct_count": len({value for _, value in values}),
            "min": min(bounds) if bounds else None,
            "max": max(bounds) if bounds else None,
        })

    anomalies.sort(key=lambda a: (a["line"], a["column"] or 0, a["kind"]))
    report.update(
        header_line=header_line, row_count=len(rows),
        columns=columns, anomalies=anomalies,
    )
    return report
