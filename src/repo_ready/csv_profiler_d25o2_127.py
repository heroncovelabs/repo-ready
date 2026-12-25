"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

The first non-blank record is the header; every later non-blank record is a
data row.  Blank lines are skipped but still count toward line numbers.  All
line numbers are 1-based physical lines of the input, and a record that spans
several lines (a quoted field holding a newline) is reported at its first line.

Dialect
-------
The delimiter is taken from the ``delimiter`` argument or detected with
:class:`csv.Sniffer` among ``,``, tab, ``;`` and ``|``; when detection fails
the delimiter defaults to ``,``.

Schema
------
Each cell is stripped of surrounding whitespace and classified as ``null``
(empty or one of :data:`NULL_TOKENS`, case-insensitive), ``bool`` (``true`` /
``false``), ``int``, ``float`` (finite decimal or exponent notation),
``iso_date`` (a valid ``YYYY-MM-DD`` calendar date) or ``string``.  Cells
missing from short rows count as null; extra cells in long rows are ignored.

A column's ``type`` is its dominant non-null kind, where ``int`` values count
toward ``float`` once the column holds any float.  Ties go to the more general
type (``string`` first).  A column without non-null values has type ``None``.
``min`` and ``max`` are computed over the values matching the column type
(numbers for ``int``/``float``, ISO strings for ``iso_date``, booleans for
``bool``, strings otherwise).

Anomalies
---------
``duplicate_header``
    A header name appears more than once; reported at the header line with
    the 0-based ``indexes`` of every occurrence.
``ragged_row``
    A data row whose field count differs from the header's.
``type_drift``
    A non-null cell whose kind does not match its column's type.
``high_null``
    A column whose null rate is at least ``null_threshold``.

Reports are plain dicts, lists, strings, numbers, booleans and ``None``, so
they serialise with :func:`json.dumps`.  Columns keep header order and
anomalies are sorted by line, then column index, with column-level
``high_null`` entries last.  Only the Python standard library is used.
"""

import csv
import io
import math
import re
from datetime import date

__all__ = ["NULL_TOKENS", "profile_csv"]

NULL_TOKENS = frozenset({"", "na", "n/a", "nan", "null", "none"})

_CANDIDATE_DELIMITERS = ",\t;|"
_SNIFF_SAMPLE_SIZE = 65536
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
# Most general first: the dominant-type tie-break prefers earlier entries.
_TYPE_PRECEDENCE = ("string", "float", "int", "iso_date", "bool")


def _classify(value: str) -> str:
    if value.lower() in NULL_TOKENS:
        return "null"
    if value.lower() in ("true", "false"):
        return "bool"
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value) and math.isfinite(float(value)):
        return "float"
    if _ISO_DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _conforms(kind: str, column_type: str | None) -> bool:
    if column_type == "string":
        return True
    return kind == column_type or (kind == "int" and column_type == "float")


def _bound_value(value: str, column_type: str) -> object:
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return value.lower() == "true"
    return value


def _detect_delimiter(text: str) -> str:
    try:
        dialect = csv.Sniffer().sniff(text[:_SNIFF_SAMPLE_SIZE], delimiters=_CANDIDATE_DELIMITERS)
    except csv.Error:
        return ","
    return dialect.delimiter


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    previous_line = 0
    for fields in reader:
        start_line = previous_line + 1
        previous_line = reader.line_num
        if fields:
            records.append((start_line, fields))
    return records


def _dominant_type(kinds: list[str]) -> str | None:
    counts = {name: kinds.count(name) for name in _TYPE_PRECEDENCE}
    if counts["float"]:
        counts["float"] += counts["int"]
        counts["int"] = 0
    best = max(_TYPE_PRECEDENCE, key=lambda name: (counts[name], -_TYPE_PRECEDENCE.index(name)))
    return best if counts[best] else None


def profile_csv(text: str, *, delimiter: str | None = None, null_threshold: float = 0.5) -> dict:
    """Profile CSV ``text`` and return a JSON-serialisable report.

    The report holds ``dialect``, ``header_line``, ``row_count``,
    ``columns`` (one dict per header field, in header order) and
    ``anomalies``.
    """
    if not 0.0 <= null_threshold <= 1.0:
        raise ValueError("null_threshold must be between 0 and 1")
    if delimiter is None:
        delimiter = _detect_delimiter(text)
    records = _read_records(text, delimiter)
    report: dict = {
        "dialect": {"delimiter": delimiter},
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
    anomalies = []

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header):
        positions.setdefault(name, []).append(index)
    for name, indexes in positions.items():
        if len(indexes) > 1:
            anomalies.append(
                {"kind": "duplicate_header", "line": header_line, "column": name, "indexes": indexes}
            )

    for line, fields in rows:
        if len(fields) != width:
            anomalies.append({"kind": "ragged_row", "line": line, "expected": width, "actual": len(fields)})

    columns = []
    for index, name in enumerate(header):
        cells = [(line, fields[index].strip() if index < len(fields) else "") for line, fields in rows]
        kinds = [_classify(value) for _, value in cells]
        null_count = kinds.count("null")
        column_type = _dominant_type(kinds)
        matching = []
        for (line, value), kind in zip(cells, kinds):
            if kind == "null":
                continue
            if _conforms(kind, column_type):
                matching.append(_bound_value(value, column_type))
            else:
                anomalies.append(
                    {
                        "kind": "type_drift",
                        "line": line,
                        "column": name,
                        "index": index,
                        "expected": column_type,
                        "actual": kind,
                        "value": value,
                    }
                )
        null_rate = round(null_count / len(rows), 6) if rows else 0.0
        columns.append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({value for (_, value), kind in zip(cells, kinds) if kind != "null"}),
                "min": min(matching) if matching else None,
                "max": max(matching) if matching else None,
            }
        )
        if rows and null_rate >= null_threshold:
            anomalies.append({"kind": "high_null", "column": name, "index": index, "null_rate": null_rate})

    anomalies.sort(key=lambda item: ("line" not in item, item.get("line", 0), item.get("index", -1)))
    report.update(header_line=header_line, row_count=len(rows), columns=columns, anomalies=anomalies)
    return report
