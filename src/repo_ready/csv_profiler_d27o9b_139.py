"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard :mod:`csv` module and
returns a JSON-serializable report.  The first non-blank record is the
header; every later non-blank record is a data row.  Blank lines are skipped
but still counted, so every reported line number is the exact 1-based
physical line on which the record starts (records holding quoted newlines
span several lines).

Dialect
-------
Unless ``delimiter`` is given, the delimiter is sniffed among ``,``, ``;``,
tab and ``|`` and falls back to ``,`` when sniffing fails.

Column profile
--------------
Cells are stripped of surrounding whitespace.  A cell is null when it is
empty or one of ``null``, ``none``, ``na``, ``n/a`` or ``nan``
(case-insensitive); cells missing from short rows are null too.  Every other
cell is classified as, in order of precedence, ``bool`` (``true``/``false``,
case-insensitive), ``int``, ``float``, ``iso_date`` (``YYYY-MM-DD``) or
``string``.

A column's type is the kind matching the most non-null cells, with ``int``
cells also counting towards ``float``; ties go to the earlier kind in
:data:`TYPES`.  A column without non-null cells is typed ``string``.
``min`` and ``max`` are computed over the cells matching the column type:
numbers for ``int``/``float``, booleans for ``bool`` and the cell text for
``iso_date`` and ``string``.  ``distinct_count`` counts distinct non-null
cells and ``null_rate`` is ``null_count / row_count`` rounded to 6 places.

Anomalies
---------
``ragged_row``
    A data row whose cell count differs from the header's.
``duplicate_header``
    A header name already used by an earlier column (reported on the header
    line, once per repeated column).
``high_null``
    A column whose ``null_rate`` exceeds ``null_threshold``; ``line`` is
    ``None`` because the anomaly concerns the whole column.
``type_drift``
    A non-null cell that does not match its column's type (``int`` cells
    match ``float`` columns and every cell matches a ``string`` column).

Every anomaly is a dict with ``kind``, ``line``, ``column`` (1-based column
position or ``None``), ``name`` (header name or ``None``) and ``message``.
Columns are listed in header order and anomalies are sorted by line
(column-wide anomalies first), column and kind, so output is deterministic.
"""

import csv
import datetime
import io
import re

__all__ = ["NULL_TOKENS", "TYPES", "profile_csv"]

TYPES = ("int", "float", "bool", "iso_date", "string")
NULL_TOKENS = frozenset({"", "null", "none", "na", "n/a", "nan"})

_SNIFF_DELIMITERS = ",;\t|"
_SNIFF_SAMPLE_SIZE = 65536
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _classify(value):
    """Return the kind of a non-null stripped cell."""
    if value.lower() in ("true", "false"):
        return "bool"
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value):
        return "float"
    if _ISO_DATE_RE.fullmatch(value):
        try:
            datetime.date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _convert(value, kind):
    """Return the comparable value of a cell matching ``kind``."""
    if kind == "int":
        return int(value)
    if kind == "float":
        return float(value)
    if kind == "bool":
        return value.lower() == "true"
    return value


def _matches(kind, column_type):
    return (
        kind == column_type
        or column_type == "string"
        or (kind == "int" and column_type == "float")
    )


def _infer_type(kind_counts):
    if not kind_counts:
        return "string"

    def score(kind):
        extra = kind_counts.get("int", 0) if kind == "float" else 0
        return kind_counts.get(kind, 0) + extra

    return max(TYPES, key=lambda kind: (score(kind), -TYPES.index(kind)))


def _sniff_delimiter(text):
    try:
        dialect = csv.Sniffer().sniff(text[:_SNIFF_SAMPLE_SIZE], delimiters=_SNIFF_DELIMITERS)
    except csv.Error:
        return ","
    return dialect.delimiter


def _read_records(text, delimiter):
    """Yield ``(line, cells)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    start = 1
    for cells in reader:
        if cells:
            yield start, cells
        start = reader.line_num + 1


def _anomaly(kind, line, column, name, message):
    return {"kind": kind, "line": line, "column": column, "name": name, "message": message}


def profile_csv(text, *, delimiter=None, null_threshold=0.5):
    """Profile CSV ``text`` and return a JSON-serializable report.

    The report holds ``dialect``, ``header``, ``row_count``, ``columns`` (one
    profile per header column, in order) and ``anomalies``.
    """
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    records = list(_read_records(text, delimiter))
    report = {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header": [],
        "row_count": 0,
        "columns": [],
        "anomalies": [],
    }
    if not records:
        return report

    header_line, raw_header = records[0]
    header = [name.strip() for name in raw_header]
    rows = records[1:]
    anomalies = []

    seen = set()
    for position, name in enumerate(header, start=1):
        if name in seen:
            anomalies.append(
                _anomaly("duplicate_header", header_line, position, name,
                         f"header name {name!r} is repeated")
            )
        seen.add(name)

    for line, cells in rows:
        if len(cells) != len(header):
            anomalies.append(
                _anomaly("ragged_row", line, None, None,
                         f"expected {len(header)} cells, found {len(cells)}")
            )

    columns = []
    for index, name in enumerate(header):
        cells = []
        for line, row in rows:
            value = row[index].strip() if index < len(row) else ""
            if value.lower() not in NULL_TOKENS:
                cells.append((line, value, _classify(value)))

        kind_counts = {}
        for _, _, kind in cells:
            kind_counts[kind] = kind_counts.get(kind, 0) + 1
        column_type = _infer_type(kind_counts)

        bounds = []
        for line, value, kind in cells:
            if _matches(kind, column_type):
                bounds.append(_convert(value, column_type))
            else:
                anomalies.append(
                    _anomaly("type_drift", line, index + 1, name,
                             f"value {value!r} is {kind}, expected {column_type}")
                )

        null_count = len(rows) - len(cells)
        null_rate = round(null_count / len(rows), 6) if rows else 0.0
        if null_rate > null_threshold:
            anomalies.append(
                _anomaly("high_null", None, index + 1, name,
                         f"null rate {null_rate} exceeds {null_threshold}")
            )

        columns.append({
            "index": index + 1,
            "name": name,
            "type": column_type,
            "null_count": null_count,
            "null_rate": null_rate,
            "distinct_count": len({value for _, value, _ in cells}),
            "min": min(bounds) if bounds else None,
            "max": max(bounds) if bounds else None,
        })

    anomalies.sort(key=lambda item: (
        item["line"] is not None,
        item["line"] or 0,
        item["column"] or 0,
        item["kind"],
    ))
    report.update(header=header, row_count=len(rows), columns=columns, anomalies=anomalies)
    return report
