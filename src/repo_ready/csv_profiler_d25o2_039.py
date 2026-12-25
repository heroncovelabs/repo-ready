"""Profile CSV text and detect data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module.  The first non-blank record is the header; every later non-blank
record is a data row.  Blank lines are skipped but still counted, so every
reported line number is the exact 1-based physical line on which a record
starts (quoted fields may span several lines).

Dialect
-------
The delimiter is sniffed from ``,``, ``;``, tab and ``|`` with
:class:`csv.Sniffer`, falling back to ``,``.  Pass ``delimiter`` to skip
sniffing.

Column profile
--------------
Cells are stripped of surrounding whitespace.  Empty cells and the tokens
``na``, ``n/a``, ``null``, ``none`` and ``nan`` (case-insensitive) are null.
Every other cell is classified as ``bool`` (``true``/``false``), ``int``,
``float``, ``iso_date`` (``YYYY-MM-DD``) or ``string``.

A column's type is its most common cell type, where ``int`` cells count as
``float`` once the column holds any float.  When two types tie for most
common the column is ``string``; a column with no non-null cells has type
``None``.  ``min`` and ``max`` are taken over the cells matching the column
type (dates are reported in ISO format).  ``distinct_count`` counts distinct
non-null cell values and ``null_rate`` is ``null_count / row_count``.

Anomalies
---------
``ragged_row``
    A data row has a different number of fields than the header.  Missing
    cells are profiled as null and extra cells are ignored.
``duplicate_header``
    A header name repeats an earlier one (reported for each repeat).
``high_null``
    A column's null rate exceeds ``null_threshold``; ``line`` is ``None``.
``type_drift``
    A non-null cell does not match its column type.  ``int`` cells are
    compatible with ``float`` columns and every cell fits a ``string`` column.

Each anomaly is a dict with ``kind``, ``line``, ``column`` (the header name,
or ``None``) and ``message``.  Anomalies are sorted by line (column-level
anomalies last), then column position, then kind.  Columns are listed in
header order.  The report contains only JSON-serializable values and is fully
deterministic.
"""

import csv
import io
import math
import re
from collections import Counter
from datetime import date

__all__ = ["NULL_TOKENS", "profile_csv"]

NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none", "nan"})

_BOM = chr(0xFEFF)
_SNIFF_DELIMITERS = ",;\t|"
_SNIFF_SAMPLE_CHARS = 65536
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _classify(value: str) -> str:
    """Return the type name of a non-null, stripped cell value."""
    if value.lower() in ("true", "false"):
        return "bool"
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value) and math.isfinite(float(value)):
        return "float"
    if _DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _convert(value: str, type_name: str) -> object:
    """Convert a cell matching ``type_name`` to a comparable Python value."""
    if type_name == "bool":
        return value.lower() == "true"
    if type_name == "int":
        return int(value)
    if type_name == "float":
        return float(value)
    if type_name == "iso_date":
        return date.fromisoformat(value)
    return value


def _fits(cell_type: str, column_type: str) -> bool:
    return cell_type == column_type or column_type == "string" or (
        cell_type == "int" and column_type == "float"
    )


def _column_type(type_counts: Counter) -> str | None:
    counts = Counter(type_counts)
    if counts["float"]:
        counts["float"] += counts.pop("int", 0)
    ranked = sorted(((n, t) for t, n in counts.items() if n), reverse=True)
    if not ranked:
        return None
    if len(ranked) > 1 and ranked[0][0] == ranked[1][0]:
        return "string"
    return ranked[0][1]


def _sniff_delimiter(text: str) -> str:
    try:
        dialect = csv.Sniffer().sniff(
            text[:_SNIFF_SAMPLE_CHARS], delimiters=_SNIFF_DELIMITERS
        )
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


def _anomaly(kind: str, line: int | None, column: str | None, message: str) -> dict:
    return {"kind": kind, "line": line, "column": column, "message": message}


def profile_csv(
    text: str, *, delimiter: str | None = None, null_threshold: float = 0.5
) -> dict:
    """Profile CSV ``text`` and return a JSON-serializable report.

    The report has ``dialect`` (``{"delimiter": ...}``), ``header_line``
    (``None`` for empty input), ``row_count``, ``columns`` and ``anomalies``.
    """
    text = text.removeprefix(_BOM)
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    records = _read_records(text, delimiter)
    report = {
        "dialect": {"delimiter": delimiter},
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "anomalies": [],
    }
    if not records:
        return report

    header_line, header = records[0]
    names = [name.strip() for name in header]
    rows = records[1:]
    width = len(names)
    anomalies = []  # (sort key, anomaly)

    first_position: dict[str, int] = {}
    for index, name in enumerate(names):
        if name in first_position:
            message = (
                f"header {name!r} at position {index + 1} duplicates "
                f"position {first_position[name] + 1}"
            )
            anomalies.append(
                ((0, header_line, index, "duplicate_header"),
                 _anomaly("duplicate_header", header_line, name, message))
            )
        else:
            first_position[name] = index

    cells: list[list[tuple[int, str | None, str | None]]] = [[] for _ in names]
    for line, fields in rows:
        if len(fields) != width:
            message = f"expected {width} fields, found {len(fields)}"
            anomalies.append(
                ((0, line, -1, "ragged_row"),
                 _anomaly("ragged_row", line, None, message))
            )
        for index in range(width):
            value = fields[index].strip() if index < len(fields) else ""
            if value.lower() in NULL_TOKENS:
                cells[index].append((line, None, None))
            else:
                cells[index].append((line, value, _classify(value)))

    row_count = len(rows)
    columns = []
    for index, name in enumerate(names):
        values = [(line, v, t) for line, v, t in cells[index] if v is not None]
        null_count = row_count - len(values)
        column_type = _column_type(Counter(t for _, _, t in values))
        typed = [_convert(v, column_type) for _, v, t in values if _fits(t, column_type)]
        low = min(typed, default=None)
        high = max(typed, default=None)
        if column_type == "iso_date" and typed:
            low, high = low.isoformat(), high.isoformat()
        null_rate = round(null_count / row_count, 6) if row_count else 0.0
        columns.append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({v for _, v, _ in values}),
                "min": low,
                "max": high,
            }
        )
        if row_count and null_rate > null_threshold:
            message = f"null rate {null_rate} exceeds threshold {null_threshold}"
            anomalies.append(
                ((1, 0, index, "high_null"),
                 _anomaly("high_null", None, name, message))
            )
        for line, value, cell_type in values:
            if not _fits(cell_type, column_type):
                message = f"value {value!r} is {cell_type}, expected {column_type}"
                anomalies.append(
                    ((0, line, index, "type_drift"),
                     _anomaly("type_drift", line, name, message))
                )

    anomalies.sort(key=lambda item: item[0])
    report.update(
        header_line=header_line,
        row_count=row_count,
        columns=columns,
        anomalies=[anomaly for _, anomaly in anomalies],
    )
    return report
