"""Profile CSV text: infer a column schema and detect data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module only.  The first non-blank record is the header; blank lines are
skipped but still counted, so every reported line number is the 1-based
physical line on which a record starts (quoted fields may span lines).

Dialect
-------
When no ``delimiter`` is given it is sniffed from the first
``SNIFF_SAMPLE_CHARS`` characters among ``,``, ``;``, tab and ``|``, falling
back to ``,``.  The quote character is always ``"``.

Value types
-----------
Every cell is stripped and classified as ``null`` (empty or one of
``NULL_TOKENS``, case-insensitive), ``bool`` (``true``/``false``/``yes``/
``no``), ``int``, ``float`` (finite decimal or exponent notation),
``iso_date`` (a valid ``YYYY-MM-DD`` calendar date) or ``string``.

A column's type is ``float`` when its non-null values are a mix of ``int``
and ``float``; otherwise it is the most frequent value type (``int`` and
``float`` count together as numeric), ties broken in the order ``int``,
``float``, ``bool``, ``iso_date``, ``string``.  An all-null column is
``string``.  ``min``/``max`` are computed over the values that match the
column type (numbers, booleans, ISO date strings or strings compared by code
point) and are ``None`` when there are none.  ``distinct_count`` counts
distinct non-null stripped values.  Cells missing from short rows count as
null; extra cells in long rows are ignored.

Anomalies
---------
Every anomaly is a dict with ``kind``, ``line``, ``column`` (0-based index or
``None``) and ``message`` plus kind-specific fields:

``duplicate_header``
    A header name repeats an earlier one (``name``, ``first_column``).
``ragged_row``
    A data row has a different cell count than the header (``expected``,
    ``actual``).
``high_null``
    A column's null rate is at least ``high_null_threshold``; ``line`` is the
    header line and ``null_lines`` lists the rows holding nulls.
``type_drift``
    A non-null value does not match its column type (``name``, ``expected``,
    ``actual``, ``value``).  ``int`` values never drift in a ``float`` column.

Anomalies are sorted by line, column and kind; columns are listed in header
order.  The report holds only JSON-serializable built-in values and is fully
deterministic for a given input.
"""

import csv
import datetime
import io
import re
from collections import Counter
from typing import Any

NULL_TOKENS = frozenset({"", "na", "n/a", "nan", "null", "none", "-"})
TRUE_TOKENS = frozenset({"true", "yes"})
FALSE_TOKENS = frozenset({"false", "no"})
TYPE_ORDER = ("int", "float", "bool", "iso_date", "string")
CANDIDATE_DELIMITERS = ",;\t|"
SNIFF_SAMPLE_CHARS = 8192
DEFAULT_HIGH_NULL_THRESHOLD = 0.5

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def classify_value(raw: str) -> str:
    """Return the value type of a single cell (``null`` or a column type)."""
    value = raw.strip()
    lowered = value.lower()
    if lowered in NULL_TOKENS:
        return "null"
    if lowered in TRUE_TOKENS or lowered in FALSE_TOKENS:
        return "bool"
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value):
        return "float"
    if _DATE_RE.fullmatch(value):
        try:
            datetime.date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _convert(value: str, value_type: str) -> Any:
    if value_type == "int":
        return int(value)
    if value_type == "float":
        return float(value)
    if value_type == "bool":
        return value.lower() in TRUE_TOKENS
    return value


def _matches(value_type: str, column_type: str) -> bool:
    return value_type == column_type or (value_type == "int" and column_type == "float")


def _infer_column_type(type_counts: Counter) -> str:
    if not type_counts:
        return "string"
    numeric = type_counts["int"] + type_counts["float"]
    merged = Counter({t: n for t, n in type_counts.items() if t not in ("int", "float")})
    if numeric:
        merged["float" if type_counts["float"] else "int"] = numeric
    return min(merged, key=lambda t: (-merged[t], TYPE_ORDER.index(t)))


def _sniff_delimiter(text: str) -> str:
    try:
        dialect = csv.Sniffer().sniff(text[:SNIFF_SAMPLE_CHARS], delimiters=CANDIDATE_DELIMITERS)
    except csv.Error:
        return ","
    return dialect.delimiter


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, cells)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, quotechar='"')
    records = []
    previous_end = 0
    for cells in reader:
        start_line = previous_end + 1
        previous_end = reader.line_num
        if cells and not (len(cells) == 1 and not cells[0].strip()):
            records.append((start_line, cells))
    return records


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict[str, Any]:
    """Profile CSV ``text`` and return a JSON-serializable report."""
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    records = _read_records(text, delimiter)
    report: dict[str, Any] = {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header_line": None,
        "row_count": 0,
        "column_count": 0,
        "columns": [],
        "anomalies": [],
    }
    if not records:
        return report

    header_line, header = records[0]
    names = [name.strip() for name in header]
    rows = records[1:]
    anomalies: list[dict[str, Any]] = []

    first_seen: dict[str, int] = {}
    for index, name in enumerate(names):
        if name in first_seen:
            anomalies.append(
                {
                    "kind": "duplicate_header",
                    "line": header_line,
                    "column": index,
                    "name": name,
                    "first_column": first_seen[name],
                    "message": f"header {name!r} duplicates column {first_seen[name]}",
                }
            )
        else:
            first_seen[name] = index

    for line, cells in rows:
        if len(cells) != len(names):
            anomalies.append(
                {
                    "kind": "ragged_row",
                    "line": line,
                    "column": None,
                    "expected": len(names),
                    "actual": len(cells),
                    "message": f"row has {len(cells)} cells, expected {len(names)}",
                }
            )

    columns = []
    for index, name in enumerate(names):
        cells = [(line, row[index].strip() if index < len(row) else "") for line, row in rows]
        typed = [(line, value, classify_value(value)) for line, value in cells]
        null_lines = [line for line, _, value_type in typed if value_type == "null"]
        non_null = [(line, value, t) for line, value, t in typed if t != "null"]
        column_type = _infer_column_type(Counter(t for _, _, t in non_null))
        bounds = [_convert(value, t) for _, value, t in non_null if _matches(t, column_type)]
        if column_type == "float":
            bounds = [float(b) for b in bounds]
        null_rate = round(len(null_lines) / len(rows), 6) if rows else 0.0
        columns.append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "null_count": len(null_lines),
                "null_rate": null_rate,
                "distinct_count": len({value for _, value, _ in non_null}),
                "min": min(bounds) if bounds else None,
                "max": max(bounds) if bounds else None,
            }
        )
        if rows and null_rate >= high_null_threshold:
            anomalies.append(
                {
                    "kind": "high_null",
                    "line": header_line,
                    "column": index,
                    "name": name,
                    "null_rate": null_rate,
                    "null_lines": null_lines,
                    "message": f"column {name!r} null rate {null_rate} >= {high_null_threshold}",
                }
            )
        for line, value, value_type in non_null:
            if not _matches(value_type, column_type):
                anomalies.append(
                    {
                        "kind": "type_drift",
                        "line": line,
                        "column": index,
                        "name": name,
                        "expected": column_type,
                        "actual": value_type,
                        "value": value,
                        "message": f"column {name!r} expected {column_type}, got {value_type}",
                    }
                )

    anomalies.sort(key=lambda a: (a["line"], -1 if a["column"] is None else a["column"], a["kind"]))
    report.update(
        header_line=header_line,
        row_count=len(rows),
        column_count=len(names),
        columns=columns,
        anomalies=anomalies,
    )
    return report
