"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module.  The first non-blank record is the header; every later non-blank
record is a data row.  Blank lines are skipped but still count towards line
numbers, and a quoted field spanning several lines is reported at the line
where its record starts.  All line numbers are 1-based.

Cell values are stripped of surrounding whitespace.  A cell is null when it is
empty or one of ``null``, ``none``, ``na`` or ``n/a`` (case-insensitive).
Every other cell is classified as exactly one of:

``int``       optional sign followed by digits, e.g. ``-42``
``float``     decimal or exponent notation, e.g. ``3.5``, ``.5``, ``1e3``
``bool``      ``true``, ``false``, ``yes`` or ``no`` (case-insensitive)
``iso_date``  a valid ``YYYY-MM-DD`` calendar date
``string``    anything else

A column's type is the most common kind among its non-null cells; ``int``
cells count as ``float`` when the column also holds floats, and ties go to
the kind listed first above.  A column without non-null cells is ``string``.
``distinct_count`` counts the distinct non-null values of a column.
``min`` and ``max`` are computed over the cells that conform to the column
type (dates and strings compare as text) and are ``None`` when there are none.

Short rows are padded with nulls and long rows are truncated before column
statistics are gathered; both are reported as ``ragged_row`` issues.

Issue kinds
-----------
``duplicate_header``  a header name repeats an earlier one (reported at the
                      later column)
``ragged_row``        a row's field count differs from the header's
``type_drift``        a non-null cell does not conform to its column type
``high_null``         a column's null rate exceeds ``null_threshold``

Only the Python standard library is used and reports are deterministic and
JSON-serializable: columns follow header order and issues are sorted by line,
column index and kind.
"""

import csv
import io
import re
from collections import Counter
from datetime import date

__all__ = ["NULL_TOKENS", "TYPES", "classify_value", "profile_csv"]

NULL_TOKENS = frozenset({"", "null", "none", "na", "n/a"})
TYPES = ("int", "float", "bool", "iso_date", "string")

_BOOL_TOKENS = {"true": True, "yes": True, "false": False, "no": False}
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_SNIFF_DELIMITERS = ",;\t|"
_ISSUE_ORDER = {"duplicate_header": 0, "ragged_row": 1, "type_drift": 2, "high_null": 3}


def _is_null(value: str) -> bool:
    return value.lower() in NULL_TOKENS


def classify_value(value: str) -> str | None:
    """Return the kind of a stripped cell value, or ``None`` when it is null."""
    if _is_null(value):
        return None
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value):
        return "float"
    if value.lower() in _BOOL_TOKENS:
        return "bool"
    if _DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _convert(value: str, column_type: str):
    """Convert a conforming cell to a comparable, JSON-serializable value."""
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return _BOOL_TOKENS[value.lower()]
    return value


def _column_type(kinds: list[str]) -> str:
    counts = Counter(kinds)
    if "int" in counts and "float" in counts:
        counts["float"] += counts.pop("int")
    if not counts:
        return "string"
    return max(TYPES, key=lambda kind: (counts.get(kind, 0), -TYPES.index(kind)))


def _conforms(kind: str, column_type: str) -> bool:
    return kind == column_type or (kind == "int" and column_type == "float")


def _sniff_delimiter(text: str) -> str:
    sample = "\n".join(text.splitlines()[:20])
    try:
        return csv.Sniffer().sniff(sample, delimiters=_SNIFF_DELIMITERS).delimiter
    except csv.Error:
        return ","


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, stripped_fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    previous_line = 0
    for row in reader:
        start_line = previous_line + 1
        previous_line = reader.line_num
        fields = [field.strip() for field in row]
        if fields and fields != [""]:
            records.append((start_line, fields))
    return records


def _issue(kind: str, line: int, column_index: int | None, message: str) -> dict:
    return {"kind": kind, "line": line, "column_index": column_index, "message": message}


def profile_csv(text: str, *, delimiter: str | None = None, null_threshold: float = 0.5) -> dict:
    """Profile CSV ``text`` and detect data-quality anomalies.

    Args:
        text: The CSV document.
        delimiter: Field delimiter; sniffed from ``,``, ``;``, tab and ``|``
            when ``None`` (falling back to ``,``).
        null_threshold: A column whose null rate is strictly greater than
            this value (between ``0`` and ``1``) gets a ``high_null`` issue.

    Returns:
        A dict with ``dialect`` (``delimiter``), ``header_line`` (``None``
        for empty input), ``row_count``, ``columns`` (one dict per header
        column with ``index``, ``name``, ``type``, ``null_count``,
        ``null_rate``, ``distinct_count``, ``min`` and ``max``), sorted
        ``issues`` (``kind``, ``line``, ``column_index``, ``message``) and
        ``ok`` (true when there are no issues).
    """
    if not 0 <= null_threshold <= 1:
        raise ValueError(f"null_threshold must be between 0 and 1, got {null_threshold}")
    if delimiter is None:
        delimiter = _sniff_delimiter(text)

    records = _read_records(text, delimiter)
    if not records:
        return {
            "dialect": {"delimiter": delimiter},
            "header_line": None,
            "row_count": 0,
            "columns": [],
            "issues": [],
            "ok": True,
        }

    header_line, header = records[0]
    rows = records[1:]
    width = len(header)
    issues = []

    first_seen: dict[str, int] = {}
    for index, name in enumerate(header):
        if name in first_seen:
            message = f"duplicate header {name!r} (first at column {first_seen[name]})"
            issues.append(_issue("duplicate_header", header_line, index, message))
        else:
            first_seen[name] = index

    cells: list[list[tuple[int, str]]] = [[] for _ in header]
    for line, fields in rows:
        if len(fields) != width:
            message = f"expected {width} fields, got {len(fields)}"
            issues.append(_issue("ragged_row", line, None, message))
        padded = fields[:width] + [""] * (width - len(fields))
        for index, value in enumerate(padded):
            cells[index].append((line, value))

    columns = []
    for index, name in enumerate(header):
        kinds = [(line, value, classify_value(value)) for line, value in cells[index]]
        non_null = [(line, value, kind) for line, value, kind in kinds if kind is not None]
        column_type = _column_type([kind for _, _, kind in non_null])
        conforming = []
        for line, value, kind in non_null:
            if _conforms(kind, column_type):
                conforming.append(_convert(value, column_type))
            else:
                message = f"value {value!r} is {kind}, column {name!r} is {column_type}"
                issues.append(_issue("type_drift", line, index, message))

        null_count = len(kinds) - len(non_null)
        null_rate = round(null_count / len(rows), 6) if rows else 0.0
        if null_rate > null_threshold:
            message = f"column {name!r} is {null_rate:.1%} null ({null_count}/{len(rows)} rows)"
            issues.append(_issue("high_null", header_line, index, message))

        columns.append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({value for _, value, _ in non_null}),
                "min": min(conforming) if conforming else None,
                "max": max(conforming) if conforming else None,
            }
        )

    issues.sort(
        key=lambda issue: (
            issue["line"],
            -1 if issue["column_index"] is None else issue["column_index"],
            _ISSUE_ORDER[issue["kind"]],
        )
    )
    return {
        "dialect": {"delimiter": delimiter},
        "header_line": header_line,
        "row_count": len(rows),
        "columns": columns,
        "issues": issues,
        "ok": not issues,
    }
