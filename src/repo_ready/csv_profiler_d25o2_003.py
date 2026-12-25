"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module and returns a JSON-serializable report.  The first non-blank row is
the header; blank lines are skipped.  Every row is identified by the 1-based
physical line on which it starts, so quoted fields spanning several lines do
not shift later line numbers.

Column profiles
---------------
Values are stripped of surrounding whitespace.  A value is *null* when it is
empty or one of ``NULL_TOKENS`` (case-insensitive); missing cells in short
rows count as null too.  Each non-null value is classified as ``bool``
(``true``/``false``), ``int``, ``float`` (finite decimal or exponent
notation), ``iso_date`` (a valid ``YYYY-MM-DD`` calendar date) or ``string``.

A column's type is its most common kind, where ``int`` values count towards
``float`` whenever the column holds any ``float``.  Ties go to the first kind
in ``string``, ``iso_date``, ``float``, ``int``, ``bool`` order; a column
with no values is ``string``.  ``min`` and ``max`` are taken over the values
that conform to the column type (``None`` if there are none); ISO dates are
reported as strings.  ``distinct_count`` counts distinct non-null values and
``null_rate`` is the null fraction of data rows, rounded to 6 places.

Anomalies
---------
``duplicate_header``
    A header name repeats an earlier one; reported at the header line.
``ragged_row``
    A data row has more or fewer fields than the header.
``high_null``
    A column's null rate exceeds ``high_null_threshold``; reported at the
    header line.
``type_drift``
    A non-null cell does not conform to its column's type.

Every anomaly is a dict with ``kind``, 1-based ``line``, 0-based ``column``
(``None`` for whole-row issues), column ``name`` and ``message``.  Columns
appear in header order and anomalies are sorted by line, column and kind, so
the report is fully deterministic.
"""

import csv
import io
import re
from collections import Counter
from datetime import date

__all__ = ["NULL_TOKENS", "TYPES", "profile_csv"]

NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})
TYPES = ("string", "iso_date", "float", "int", "bool")

_SNIFF_DELIMITERS = ",;\t|"
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _classify(value: str) -> str:
    """Return the kind of a stripped, non-null cell value."""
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
    return kind == column_type or column_type == "string" or (kind == "int" and column_type == "float")


def _convert(value: str, column_type: str) -> object:
    """Convert a conforming value to its JSON-serializable typed form."""
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return value.lower() == "true"
    return value


def _infer_type(kinds: Counter) -> str:
    counts = Counter(kinds)
    if counts["float"]:
        counts["float"] += counts.pop("int", 0)
    if not counts:
        return "string"
    return max(TYPES, key=lambda kind: (counts[kind], -TYPES.index(kind)))


def _sniff_dialect(text: str) -> tuple[str, str]:
    sample = "\n".join(text.splitlines()[:20])
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=_SNIFF_DELIMITERS)
    except csv.Error:
        return ",", '"'
    return dialect.delimiter, dialect.quotechar or '"'


def _read_rows(text: str, delimiter: str, quotechar: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank row."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, quotechar=quotechar)
    rows = []
    previous_line = 0
    for fields in reader:
        start_line = previous_line + 1
        previous_line = reader.line_num
        if fields:
            rows.append((start_line, fields))
    return rows


def _anomaly(kind: str, line: int, column: int | None, name: str | None, message: str) -> dict:
    return {"kind": kind, "line": line, "column": column, "name": name, "message": message}


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = 0.5,
) -> dict:
    """Profile CSV ``text`` and return a deterministic JSON-serializable report.

    ``delimiter`` defaults to one sniffed from the first lines (``,``, ``;``,
    tab or ``|``, falling back to ``,``).
    """
    if delimiter is None:
        delimiter, quotechar = _sniff_dialect(text)
    else:
        quotechar = '"'
    rows = _read_rows(text, delimiter, quotechar)
    report = {
        "dialect": {"delimiter": delimiter, "quotechar": quotechar},
        "header": [],
        "row_count": 0,
        "columns": [],
        "anomalies": [],
    }
    if not rows:
        return report

    header_line, raw_header = rows[0]
    header = [name.strip() for name in raw_header]
    data = rows[1:]
    width = len(header)
    anomalies = []

    seen = set()
    for index, name in enumerate(header):
        if name in seen:
            anomalies.append(_anomaly("duplicate_header", header_line, index, name, f"duplicate header name {name!r}"))
        seen.add(name)

    for line, fields in data:
        if len(fields) != width:
            anomalies.append(
                _anomaly("ragged_row", line, None, None, f"expected {width} fields, found {len(fields)}")
            )

    columns = []
    for index, name in enumerate(header):
        cells = []
        null_count = 0
        for line, fields in data:
            value = fields[index].strip() if index < len(fields) else ""
            if value.lower() in NULL_TOKENS:
                null_count += 1
            else:
                cells.append((line, value, _classify(value)))

        column_type = _infer_type(Counter(kind for _, _, kind in cells))
        typed = []
        for line, value, kind in cells:
            if _conforms(kind, column_type):
                typed.append(_convert(value, column_type))
            else:
                anomalies.append(
                    _anomaly("type_drift", line, index, name, f"value {value!r} is {kind}, expected {column_type}")
                )

        null_rate = round(null_count / len(data), 6) if data else 0.0
        if null_rate > high_null_threshold:
            anomalies.append(
                _anomaly(
                    "high_null",
                    header_line,
                    index,
                    name,
                    f"null rate {null_rate} exceeds {high_null_threshold}",
                )
            )
        columns.append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({value for _, value, _ in cells}),
                "min": min(typed) if typed else None,
                "max": max(typed) if typed else None,
            }
        )

    anomalies.sort(key=lambda a: (a["line"], -1 if a["column"] is None else a["column"], a["kind"]))
    report.update(header=header, row_count=len(data), columns=columns, anomalies=anomalies)
    return report
