"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module only.  The delimiter is sniffed from ``,``, ``;``, tab and ``|``
(falling back to ``,``) unless given explicitly.  The first non-blank record
is the header; blank lines are skipped but still counted, so every reported
line number is the exact 1-based physical line on which a record starts.

Value types
-----------
Each cell is stripped and classified as one of:

``null``
    empty, or one of ``na``, ``n/a``, ``null``, ``none`` (case-insensitive).
``bool``
    ``true`` or ``false`` (case-insensitive).
``int``
    an optionally signed run of digits.
``float``
    an optionally signed decimal or exponent number (no ``nan``/``inf``).
``iso_date``
    a valid calendar date in ``YYYY-MM-DD`` form.
``string``
    anything else.

A column's type is its most frequent non-null value type, where ``int``
values count towards ``float`` when the column also holds floats.  Ties go
to the type listed first in :data:`TYPES`; a column without values is
``string``.  ``min``/``max`` are computed over values matching the column
type (numbers as JSON numbers, dates as ISO strings, strings
lexicographically).

Anomalies
---------
``duplicate_header``
    a header name already used by an earlier column.
``ragged_row``
    a record whose field count differs from the header's.  Missing cells are
    profiled as nulls and extra cells are ignored.
``high_null``
    a column whose null rate exceeds ``null_threshold``; ``lines`` lists
    every row holding a null in that column.
``type_drift``
    a non-null cell whose type does not match its column type.

Every anomaly is a dict with ``kind``, ``column_index``, ``column``,
``lines`` and ``message``.  Anomalies are sorted by first line, column index
and kind; columns keep header order.  The report contains only JSON types
and is fully deterministic.
"""

import csv
import io
import re
from collections import Counter
from datetime import date

__all__ = ["NULL_TOKENS", "TYPES", "classify_value", "profile_csv"]

TYPES = ("int", "float", "bool", "iso_date", "string")
NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})

_CANDIDATE_DELIMITERS = ",;\t|"
_SNIFF_SAMPLE_CHARS = 64 * 1024
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+(?:\.\d*)?[eE][+-]?\d+|\.\d+[eE][+-]?\d+)")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_KIND_ORDER = {"duplicate_header": 0, "ragged_row": 1, "type_drift": 2, "high_null": 3}


def classify_value(raw: str) -> str:
    """Return ``"null"`` or one of :data:`TYPES` for a single cell."""
    value = raw.strip()
    lowered = value.lower()
    if lowered in NULL_TOKENS:
        return "null"
    if lowered in ("true", "false"):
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


def _convert(value: str, column_type: str) -> object:
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return value.lower() == "true"
    return value


def _column_type(type_counts: Counter) -> str:
    counts = dict(type_counts)
    if "float" in counts and "int" in counts:
        counts["float"] += counts.pop("int")
    if not counts:
        return "string"
    return max(TYPES, key=lambda name: (counts.get(name, 0), -TYPES.index(name)))


def _matches(value_type: str, column_type: str) -> bool:
    return value_type == column_type or (value_type == "int" and column_type == "float")


def _sniff_dialect(text: str, delimiter: str | None) -> type[csv.Dialect]:
    if delimiter is not None:
        return type("ExplicitDialect", (csv.excel,), {"delimiter": delimiter})
    try:
        return csv.Sniffer().sniff(text[:_SNIFF_SAMPLE_CHARS], delimiters=_CANDIDATE_DELIMITERS)
    except csv.Error:
        return csv.excel


def _read_records(text: str, dialect: type[csv.Dialect]) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text), dialect)
    records = []
    previous_end = 0
    for fields in reader:
        start_line = previous_end + 1
        previous_end = reader.line_num
        if fields:
            records.append((start_line, fields))
    return records


def _anomaly(kind: str, column_index: int | None, column: str | None, lines: list[int], message: str) -> dict:
    return {
        "kind": kind,
        "column_index": column_index,
        "column": column,
        "lines": lines,
        "message": message,
    }


def profile_csv(text: str, *, delimiter: str | None = None, null_threshold: float = 0.5) -> dict:
    """Profile CSV ``text`` and return a JSON-serializable report.

    ``delimiter`` overrides sniffing.  A column is reported as ``high_null``
    when its null rate is strictly greater than ``null_threshold``.
    """
    dialect = _sniff_dialect(text, delimiter)
    records = _read_records(text, dialect)
    report = {
        "dialect": {"delimiter": dialect.delimiter, "quotechar": dialect.quotechar},
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "anomalies": [],
    }
    if not records:
        return report

    header_line, header = records[0]
    rows = records[1:]
    anomalies = []

    first_seen: dict[str, int] = {}
    for index, name in enumerate(header):
        if name in first_seen:
            anomalies.append(
                _anomaly(
                    "duplicate_header",
                    index,
                    name,
                    [header_line],
                    f"header {name!r} duplicates column {first_seen[name]}",
                )
            )
        else:
            first_seen[name] = index

    width = len(header)
    for line, fields in rows:
        if len(fields) != width:
            anomalies.append(
                _anomaly("ragged_row", None, None, [line], f"expected {width} fields, found {len(fields)}")
            )

    columns = []
    for index, name in enumerate(header):
        cells = [(line, fields[index].strip() if index < len(fields) else "") for line, fields in rows]
        typed = [(line, value, classify_value(value)) for line, value in cells]
        type_counts = Counter(value_type for _, _, value_type in typed if value_type != "null")
        column_type = _column_type(type_counts)
        null_lines = [line for line, _, value_type in typed if value_type == "null"]
        matching = []
        for line, value, value_type in typed:
            if value_type == "null":
                continue
            if _matches(value_type, column_type):
                matching.append(_convert(value, column_type))
            else:
                anomalies.append(
                    _anomaly(
                        "type_drift",
                        index,
                        name,
                        [line],
                        f"expected {column_type}, found {value_type} value {value!r}",
                    )
                )
        null_rate = round(len(null_lines) / len(rows), 6) if rows else 0.0
        if null_rate > null_threshold:
            anomalies.append(
                _anomaly(
                    "high_null",
                    index,
                    name,
                    null_lines,
                    f"null rate {null_rate} exceeds threshold {null_threshold}",
                )
            )
        columns.append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "type_counts": {value_type: type_counts[value_type] for value_type in TYPES if type_counts[value_type]},
                "null_count": len(null_lines),
                "null_rate": null_rate,
                "distinct_count": len({value for _, value, value_type in typed if value_type != "null"}),
                "min": min(matching) if matching else None,
                "max": max(matching) if matching else None,
            }
        )

    anomalies.sort(
        key=lambda item: (
            item["lines"][0] if item["lines"] else 0,
            -1 if item["column_index"] is None else item["column_index"],
            _KIND_ORDER[item["kind"]],
        )
    )
    report["header_line"] = header_line
    report["row_count"] = len(rows)
    report["columns"] = columns
    report["anomalies"] = anomalies
    return report
