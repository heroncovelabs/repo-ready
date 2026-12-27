"""Profile CSV text: infer a column schema and detect data-quality anomalies.

The first non-blank record is the header; every later non-blank record is a
data row.  Blank lines are ignored.  Line numbers are 1-based physical lines
of the input, and a record spanning several lines (a quoted field holding a
newline) is reported at the line where it starts.

Cell values are classified after stripping surrounding whitespace:

``null``
    Empty, or one of ``na``, ``n/a``, ``null``, ``none`` (case-insensitive).
``int``
    Optional sign followed by digits.
``float``
    Decimal or exponent notation; values overflowing to infinity are strings.
``bool``
    ``true`` or ``false`` (case-insensitive).
``iso_date``
    A valid calendar date written as ``YYYY-MM-DD``.
``string``
    Anything else.

A column's type is the most common kind among its non-null values, where
ints count as floats when the column also holds floats.  Ties go to
``string``, then to the earlier kind in ``int, float, bool, iso_date``; a
column with no non-null values is ``string``.  Every type accepts the values
of its own kind (``float`` also accepts ints), and ``string`` accepts
everything.  ``min``/``max`` cover the accepted values only (numbers, bools,
ISO date strings, or lexicographic strings) and are ``None`` when there are
none.  ``distinct_count`` counts distinct stripped non-null values, and
``null_rate`` is rounded to six decimals.  Rows shorter than the header
count their missing cells as null; extra cells are ignored for profiling.

Anomalies
---------
``duplicate_header``
    A header name (compared after stripping) repeats an earlier one; one
    anomaly per repeat, on the header line.
``ragged_row``
    A data row whose field count differs from the header's.
``type_drift``
    A non-null value the column type does not accept; one anomaly per cell.
``high_null``
    A column whose null rate exceeds ``null_threshold``; ``lines`` lists
    every row where the column is null.

Each anomaly is a dict with ``kind``, ``lines`` (sorted 1-based line
numbers), ``index`` (0-based column index, or ``None`` for row-level
anomalies), ``column`` (header name or ``None``) and ``message``.  Anomalies
are sorted by first line, column index and kind; columns keep header order.
The report contains only JSON-serializable values and is fully deterministic.
Only the Python standard library is used.
"""

import csv
import io
import math
import re
from datetime import date

__all__ = ["COLUMN_TYPES", "NULL_TOKENS", "profile_csv"]

COLUMN_TYPES = ("int", "float", "bool", "iso_date", "string")
NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_SNIFF_DELIMITERS = ",;\t|"
_SNIFF_SAMPLE_CHARS = 8192


def _classify(value: str) -> tuple[str, object]:
    """Return ``(kind, parsed value)`` for a stripped cell value."""
    if value.lower() in NULL_TOKENS:
        return "null", None
    if _INT_RE.fullmatch(value):
        return "int", int(value)
    if _FLOAT_RE.fullmatch(value):
        number = float(value)
        if not math.isinf(number):
            return "float", number
    lowered = value.lower()
    if lowered in ("true", "false"):
        return "bool", lowered == "true"
    if _DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            pass
        else:
            return "iso_date", value
    return "string", value


def _infer_type(kind_counts: dict[str, int]) -> str:
    counts = dict(kind_counts)
    if counts.get("float") and counts.get("int"):
        counts["float"] += counts.pop("int")
    if not counts:
        return "string"
    preference = ("string", "int", "float", "bool", "iso_date")
    return max(preference, key=lambda kind: (counts.get(kind, 0), -preference.index(kind)))


def _accepts(column_type: str, kind: str) -> bool:
    return column_type in ("string", kind) or (column_type == "float" and kind == "int")


def _detect_delimiter(text: str) -> str:
    try:
        dialect = csv.Sniffer().sniff(text[:_SNIFF_SAMPLE_CHARS], delimiters=_SNIFF_DELIMITERS)
    except csv.Error:
        return ","
    return dialect.delimiter


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    previous_line = 0
    for fields in reader:
        if fields:
            records.append((previous_line + 1, fields))
        previous_line = reader.line_num
    return records


def _anomaly(kind: str, lines: list[int], index: int | None, column: str | None, message: str) -> dict:
    return {"kind": kind, "lines": lines, "index": index, "column": column, "message": message}


def profile_csv(text: str, *, delimiter: str | None = ",", null_threshold: float = 0.5) -> dict:
    """Profile CSV ``text`` and return a JSON-serializable report.

    ``delimiter=None`` sniffs one of ``, ; TAB |`` from the start of the text,
    falling back to a comma.  A column is ``high_null`` when its null rate is
    strictly greater than ``null_threshold``.

    The report has ``dialect`` (``{"delimiter": ...}``), ``header_line``
    (``None`` for empty input), ``row_count``, ``columns`` and ``anomalies``.
    """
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

    header_line, raw_header = records[0]
    header = [name.strip() for name in raw_header]
    rows = records[1:]
    anomalies = []

    seen: set[str] = set()
    for index, name in enumerate(header):
        if name in seen:
            anomalies.append(
                _anomaly("duplicate_header", [header_line], index, name, f"duplicate header name {name!r}")
            )
        seen.add(name)

    for line, fields in rows:
        if len(fields) != len(header):
            anomalies.append(
                _anomaly(
                    "ragged_row",
                    [line],
                    None,
                    None,
                    f"expected {len(header)} fields, found {len(fields)}",
                )
            )

    columns = []
    for index, name in enumerate(header):
        cells = []
        null_lines = []
        kind_counts: dict[str, int] = {}
        for line, fields in rows:
            value = fields[index].strip() if index < len(fields) else ""
            kind, parsed = _classify(value)
            if kind == "null":
                null_lines.append(line)
                continue
            cells.append((line, value, kind, parsed))
            kind_counts[kind] = kind_counts.get(kind, 0) + 1

        column_type = _infer_type(kind_counts)
        accepted = []
        for line, value, kind, parsed in cells:
            if not _accepts(column_type, kind):
                anomalies.append(
                    _anomaly(
                        "type_drift",
                        [line],
                        index,
                        name,
                        f"value {value!r} is {kind}, column type is {column_type}",
                    )
                )
            elif column_type == "string":
                accepted.append(value)
            elif column_type == "float":
                accepted.append(float(parsed))
            else:
                accepted.append(parsed)

        null_rate = round(len(null_lines) / len(rows), 6) if rows else 0.0
        if null_lines and null_rate > null_threshold:
            anomalies.append(
                _anomaly(
                    "high_null",
                    null_lines,
                    index,
                    name,
                    f"null rate {null_rate} exceeds threshold {null_threshold}",
                )
            )
        columns.append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "non_null_count": len(cells),
                "null_count": len(null_lines),
                "null_rate": null_rate,
                "distinct_count": len({value for _, value, _, _ in cells}),
                "min": min(accepted) if accepted else None,
                "max": max(accepted) if accepted else None,
            }
        )

    anomalies.sort(key=lambda item: (item["lines"][0], -1 if item["index"] is None else item["index"], item["kind"]))
    report.update(header_line=header_line, row_count=len(rows), columns=columns, anomalies=anomalies)
    return report
