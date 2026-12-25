"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

The first non-blank record is the header; every later non-blank record is a
data row.  Blank lines are skipped but still count toward line numbers, and a
quoted field spanning several physical lines is reported at the line where its
record starts.  All line numbers are 1-based.

Dialect
-------
Unless ``delimiter`` is given, it is sniffed with :class:`csv.Sniffer` from
``,``, ``;``, tab and ``|``, falling back to ``,``.  Quoting always uses ``"``.

Values
------
Cells are stripped of surrounding whitespace.  A cell is null when it is empty
or one of ``na``, ``n/a``, ``nan``, ``null`` or ``none`` (case-insensitive);
cells missing from short rows are null too.  Every other cell is classified as
the first matching type of ``bool`` (``true``/``false``), ``int``, ``float``,
``iso_date`` (a valid ``YYYY-MM-DD``) or ``string``.

Columns
-------
A column's type is its most common value type, where ``int`` values count as
``float`` when the column also holds floats.  Ties, and columns without any
non-null value, give ``string``.  ``min``/``max`` are computed over the values
that fit the column type: numbers for ``int``/``float``, booleans for
``bool``, and ISO strings for ``iso_date`` and ``string``.

Anomalies
---------
``ragged_row``
    A data row whose field count differs from the header's.
``duplicate_header``
    A header name already used by an earlier column (reported on the header
    line).
``high_null``
    A column whose null rate exceeds ``null_threshold`` (reported on the
    header line).
``type_drift``
    A non-null cell whose type does not fit its non-``string`` column type.

Anomalies are sorted by line, column index (``0`` for row-level ones) and
kind.  Only the standard library is used and reports are deterministic and
JSON-serializable.
"""

import csv
import io
import re
from collections import Counter
from datetime import date

__all__ = ["NULL_TOKENS", "profile_csv"]

NULL_TOKENS = frozenset({"", "na", "n/a", "nan", "null", "none"})

_SNIFF_DELIMITERS = ",;\t|"
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _is_null(value: str) -> bool:
    return value.lower() in NULL_TOKENS


def _value_type(value: str) -> str:
    """Classify a stripped, non-null cell."""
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


def _convert(value: str, column_type: str):
    """Return the comparable form of ``value`` for ``column_type``."""
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return value.lower() == "true"
    return value


def _sniff_delimiter(text: str) -> str:
    try:
        return csv.Sniffer().sniff(text[:65536], delimiters=_SNIFF_DELIMITERS).delimiter
    except csv.Error:
        return ","


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, quotechar='"')
    records = []
    previous_line = 0
    for fields in reader:
        if fields:
            records.append((previous_line + 1, fields))
        previous_line = reader.line_num
    return records


def _column_type(types: list[str]) -> str:
    counts = Counter(types)
    if "float" in counts:
        counts["float"] += counts.pop("int", 0)
    ranked = counts.most_common()
    if not ranked or (len(ranked) > 1 and ranked[0][1] == ranked[1][1]):
        return "string"
    return ranked[0][0]


def _fits(value_type: str, column_type: str) -> bool:
    return column_type == "string" or value_type == column_type or (
        value_type == "int" and column_type == "float"
    )


def profile_csv(text: str, *, delimiter: str | None = None, null_threshold: float = 0.5) -> dict:
    """Profile CSV ``text`` and detect data-quality anomalies.

    Args:
        text: The CSV document.
        delimiter: Field delimiter; sniffed when ``None``.
        null_threshold: Columns whose null rate is strictly greater than this
            are reported as ``high_null``.

    Returns:
        A dict with ``dialect`` (``delimiter`` and ``quotechar``),
        ``header_line`` (``None`` for empty input), ``row_count``,
        ``column_count``, ``columns`` (in header order, each with ``index``,
        ``name``, ``type``, ``null_count``, ``null_rate``, ``distinct_count``,
        ``min`` and ``max``) and sorted ``anomalies``.
    """
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    records = _read_records(text, delimiter)
    report = {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header_line": None,
        "row_count": 0,
        "column_count": 0,
        "columns": [],
        "anomalies": [],
    }
    if not records:
        return report

    (header_line, header), rows = records[0], records[1:]
    width = len(header)
    anomalies = []

    first_index: dict[str, int] = {}
    for index, name in enumerate(header, start=1):
        if name in first_index:
            anomalies.append({
                "kind": "duplicate_header",
                "line": header_line,
                "column": index,
                "name": name,
                "first_column": first_index[name],
            })
        else:
            first_index[name] = index

    cells: list[list[tuple[int, str]]] = [[] for _ in header]
    for line, fields in rows:
        if len(fields) != width:
            anomalies.append({
                "kind": "ragged_row",
                "line": line,
                "column": 0,
                "expected": width,
                "actual": len(fields),
            })
        for position, field in enumerate(fields[:width]):
            value = field.strip()
            if not _is_null(value):
                cells[position].append((line, value))

    columns = []
    for index, (name, values) in enumerate(zip(header, cells), start=1):
        types = [_value_type(value) for _, value in values]
        column_type = _column_type(types)
        null_count = len(rows) - len(values)
        null_rate = round(null_count / len(rows), 6) if rows else 0.0
        fitting = []
        for (line, value), value_type in zip(values, types):
            if _fits(value_type, column_type):
                fitting.append(_convert(value, column_type))
            else:
                anomalies.append({
                    "kind": "type_drift",
                    "line": line,
                    "column": index,
                    "name": name,
                    "expected": column_type,
                    "actual": value_type,
                    "value": value,
                })
        if null_rate > null_threshold:
            anomalies.append({
                "kind": "high_null",
                "line": header_line,
                "column": index,
                "name": name,
                "null_rate": null_rate,
            })
        columns.append({
            "index": index,
            "name": name,
            "type": column_type,
            "null_count": null_count,
            "null_rate": null_rate,
            "distinct_count": len({value for _, value in values}),
            "min": min(fitting) if fitting else None,
            "max": max(fitting) if fitting else None,
        })

    anomalies.sort(key=lambda anomaly: (anomaly["line"], anomaly["column"], anomaly["kind"]))
    report.update(
        header_line=header_line,
        row_count=len(rows),
        column_count=width,
        columns=columns,
        anomalies=anomalies,
    )
    return report
