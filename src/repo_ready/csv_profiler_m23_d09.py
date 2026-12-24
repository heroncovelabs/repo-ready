"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module.  The first non-blank record is the header; every later non-blank
record is a data row.  Blank lines are skipped.

Dialect
-------
The delimiter is sniffed from a sample of the text among ``,``, ``;``,
``\\t`` and ``|`` (falling back to ``,``) unless one is passed explicitly.

Column profile
--------------
Cells are stripped of surrounding whitespace.  A cell is null when it is
empty or one of ``na``, ``n/a``, ``null`` or ``none`` (case-insensitive);
cells missing from short rows are null as well.  Each non-null cell is
classified as ``bool`` (``true``/``false``), ``int``, ``float``,
``iso_date`` (``YYYY-MM-DD``) or ``string``.  A column's ``type`` is the
shared type of its non-null cells, ``float`` when it mixes ``int`` and
``float``, and ``string`` otherwise (including all-null columns).

``min`` and ``max`` follow the column type: numbers for ``int``/``float``,
booleans for ``bool``, ``YYYY-MM-DD`` strings for ``iso_date`` and
lexicographic strings for ``string``; both are ``None`` without values.

Anomalies
---------
``ragged_row``
    A data row whose field count differs from the header's.
``duplicate_header``
    A header name that already appeared earlier in the header.
``high_null``
    A column whose null rate is at least ``null_threshold``; it points at
    the header line and lists the lines of the null cells.
``type_drift``
    A non-null cell whose type differs from the column's dominant (most
    common) type, when that dominant type is not ``string``.  ``int`` cells
    do not drift in a ``float`` column.

Every anomaly carries the exact 1-based physical ``line`` where its record
starts, so quoted multi-line fields do not shift later line numbers.
Columns are reported in header order and anomalies are sorted by line,
column index and kind.  The report holds only JSON-serializable values and is
fully deterministic.
"""

import csv
import io
import re
from collections import Counter
from datetime import date

__all__ = ["NULL_TOKENS", "profile_csv"]

NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})

_SNIFF_DELIMITERS = ",;\t|"
_SNIFF_SAMPLE_SIZE = 65536
_TYPE_ORDER = ("bool", "int", "float", "iso_date", "string")
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+(?:\.\d*)?[eE][+-]?\d+|\.\d+[eE][+-]?\d+)")
_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _sniff_delimiter(text: str) -> str:
    try:
        dialect = csv.Sniffer().sniff(text[:_SNIFF_SAMPLE_SIZE], delimiters=_SNIFF_DELIMITERS)
    except csv.Error:
        return ","
    return dialect.delimiter


def _is_null(value: str) -> bool:
    return value.lower() in NULL_TOKENS


def _classify(value: str) -> str:
    lowered = value.lower()
    if lowered in ("true", "false"):
        return "bool"
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value):
        return "float"
    if _ISO_DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _unify(types: set[str]) -> str:
    if len(types) == 1:
        return next(iter(types))
    if types == {"int", "float"}:
        return "float"
    return "string"


def _dominant(counts: Counter) -> str | None:
    if not counts:
        return None
    return max(_TYPE_ORDER, key=lambda name: (counts[name], -_TYPE_ORDER.index(name)))


def _convert(value: str, column_type: str) -> object:
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return value.lower() == "true"
    return value


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    previous_line = 0
    for fields in reader:
        start_line = previous_line + 1
        previous_line = reader.line_num
        if fields and any(field.strip() for field in fields):
            records.append((start_line, fields))
    return records


def _profile_column(
    index: int,
    name: str,
    header_line: int,
    rows: list[tuple[int, list[str]]],
    null_threshold: float,
) -> tuple[dict, list[dict]]:
    null_lines = []
    cells = []
    for line, fields in rows:
        value = fields[index].strip() if index < len(fields) else ""
        if _is_null(value):
            null_lines.append(line)
        else:
            cells.append((line, value, _classify(value)))

    type_counts = Counter(cell_type for _, _, cell_type in cells)
    column_type = _unify(set(type_counts)) if type_counts else "string"
    values = [_convert(value, column_type) for _, value, _ in cells]
    row_count = len(rows)
    null_rate = round(len(null_lines) / row_count, 6) if row_count else 0.0
    profile = {
        "index": index,
        "name": name,
        "type": column_type,
        "null_count": len(null_lines),
        "null_rate": null_rate,
        "distinct_count": len(set(values)),
        "min": min(values) if values else None,
        "max": max(values) if values else None,
    }

    anomalies = []
    if row_count and null_rate >= null_threshold:
        anomalies.append(
            {
                "kind": "high_null",
                "line": header_line,
                "column": name,
                "index": index,
                "null_rate": null_rate,
                "null_lines": null_lines,
            }
        )
    dominant = _dominant(type_counts)
    if dominant not in (None, "string"):
        for line, value, cell_type in cells:
            if cell_type == dominant or (dominant == "float" and cell_type == "int"):
                continue
            anomalies.append(
                {
                    "kind": "type_drift",
                    "line": line,
                    "column": name,
                    "index": index,
                    "expected": dominant,
                    "actual": cell_type,
                    "value": value,
                }
            )
    return profile, anomalies


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    null_threshold: float = 0.5,
) -> dict:
    """Profile CSV ``text`` and return a JSON-serializable report.

    The report has ``dialect`` (``delimiter``), ``row_count``, ``columns``
    in header order and ``anomalies`` sorted by line, column index and kind.
    """
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    records = _read_records(text, delimiter)
    report = {
        "dialect": {"delimiter": delimiter},
        "row_count": 0,
        "columns": [],
        "anomalies": [],
    }
    if not records:
        return report

    header_line, header_fields = records[0]
    header = [field.strip() for field in header_fields]
    rows = records[1:]
    anomalies = []

    first_index: dict[str, int] = {}
    for index, name in enumerate(header):
        if name in first_index:
            anomalies.append(
                {
                    "kind": "duplicate_header",
                    "line": header_line,
                    "column": name,
                    "index": index,
                    "first_index": first_index[name],
                }
            )
        else:
            first_index[name] = index

    for line, fields in rows:
        if len(fields) != len(header):
            anomalies.append(
                {
                    "kind": "ragged_row",
                    "line": line,
                    "expected_fields": len(header),
                    "actual_fields": len(fields),
                }
            )

    columns = []
    for index, name in enumerate(header):
        profile, column_anomalies = _profile_column(index, name, header_line, rows, null_threshold)
        columns.append(profile)
        anomalies.extend(column_anomalies)

    anomalies.sort(key=lambda item: (item["line"], item.get("index", -1), item["kind"]))
    report["row_count"] = len(rows)
    report["columns"] = columns
    report["anomalies"] = anomalies
    return report
