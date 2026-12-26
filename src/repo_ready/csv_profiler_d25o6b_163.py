"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard :mod:`csv` module.  The
first non-blank row is the header; every following non-blank row is data.

Dialect
-------
The delimiter is sniffed from ``,``, ``;``, tab and ``|`` with
:class:`csv.Sniffer`, falling back to ``,`` when sniffing fails.  An explicit
``delimiter`` argument skips sniffing.  The quote character is always ``"``.

Column profile
--------------
Each cell is stripped of surrounding whitespace and classified as one of:

``null``
    Empty, or ``na``, ``n/a``, ``null`` or ``none`` (case-insensitive).
``bool``
    ``true``, ``false``, ``yes`` or ``no`` (case-insensitive).
``int``
    An optionally signed run of decimal digits.
``float``
    A decimal or exponent literal such as ``1.5``, ``.5`` or ``1e3``.
``iso_date``
    A valid calendar date written as ``YYYY-MM-DD``.
``string``
    Anything else.

A column's ``type`` is its most frequent non-null kind, where ``int`` values
count towards ``float`` when a column holds both; ties go to the kind seen
first.  A column with no non-null values is ``string``.  ``min`` and ``max``
cover the values that conform to the column type (numbers for ``int`` and
``float``, booleans for ``bool``, ISO strings for ``iso_date`` and plain
strings otherwise) and are ``None`` when there are none.  ``distinct_count``
counts distinct non-null stripped values.  Cells missing from short rows are
treated as nulls; extra cells in long rows are ignored.

Anomalies
---------
``ragged_row``
    A data row whose field count differs from the header's.
``duplicate_header``
    A header name used by more than one column, reported once per name.
``high_null``
    A column whose null rate is at least ``null_threshold`` (only when there
    is at least one data row).  Its ``line`` is ``None``.
``type_drift``
    A non-null cell whose kind does not conform to the column type.

Lines are 1-based physical line numbers of the row's first line, so quoted
fields spanning several lines are accounted for.  Anomalies are sorted by
line (column-level ones first), column position and kind.

The report contains only dicts, lists, strings, numbers, booleans and
``None``, so it is JSON-serializable, and it is fully deterministic.
"""

import csv
import io
import re
from datetime import date

__all__ = ["TYPES", "profile_csv"]

TYPES = ("bool", "int", "float", "iso_date", "string")

_NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})
_BOOL_TOKENS = {"true": True, "yes": True, "false": False, "no": False}
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_SNIFF_DELIMITERS = ",;\t|"
_ANOMALY_ORDER = ("duplicate_header", "high_null", "ragged_row", "type_drift")


def _classify(value: str) -> str:
    """Return the kind of a stripped cell value, or ``"null"``."""
    lowered = value.lower()
    if lowered in _NULL_TOKENS:
        return "null"
    if lowered in _BOOL_TOKENS:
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
    return kind == column_type or (kind == "int" and column_type == "float")


def _convert(value: str, column_type: str) -> object:
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return _BOOL_TOKENS[value.lower()]
    return value


def _sniff_delimiter(text: str) -> str:
    try:
        return csv.Sniffer().sniff(text[:65536], delimiters=_SNIFF_DELIMITERS).delimiter
    except csv.Error:
        return ","


def _read_rows(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(first_line, fields)`` for every non-blank row."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, quotechar='"')
    rows = []
    previous_end = 0
    for fields in reader:
        if fields and any(field.strip() for field in fields):
            rows.append((previous_end + 1, fields))
        previous_end = reader.line_num
    return rows


def _infer_type(kinds: list[str]) -> str:
    counts: dict[str, int] = {}
    for kind in kinds:
        counts[kind] = counts.get(kind, 0) + 1
    if "int" in counts and "float" in counts:
        counts["float"] += counts.pop("int")
    if not counts:
        return "string"
    # dicts keep insertion order and max() returns the first maximum.
    return max(counts, key=lambda kind: counts[kind])


def _profile_column(
    index: int, name: str, cells: list[tuple[int, str]], row_count: int
) -> tuple[dict, list[tuple[int, str]]]:
    """Profile one column; return its profile and its ``(line, value)`` drift cells."""
    non_null = [(line, value, _classify(value)) for line, value in cells]
    non_null = [item for item in non_null if item[2] != "null"]
    column_type = _infer_type([kind for _, _, kind in non_null])
    conforming = [_convert(value, column_type) for _, value, kind in non_null if _conforms(kind, column_type)]
    drift = [(line, value) for line, value, kind in non_null if not _conforms(kind, column_type)]
    type_counts = {kind: 0 for kind in TYPES}
    for _, _, kind in non_null:
        type_counts[kind] += 1
    null_count = row_count - len(non_null)
    profile = {
        "index": index,
        "name": name,
        "type": column_type,
        "null_count": null_count,
        "null_rate": round(null_count / row_count, 6) if row_count else 0.0,
        "distinct_count": len({value for _, value, _ in non_null}),
        "min": min(conforming) if conforming else None,
        "max": max(conforming) if conforming else None,
        "type_counts": type_counts,
    }
    return profile, drift


def profile_csv(text: str, *, delimiter: str | None = None, null_threshold: float = 0.5) -> dict:
    """Profile CSV ``text`` and return a deterministic JSON-serializable report.

    The report has ``dialect``, ``header_line`` (``None`` for empty input),
    ``row_count``, ``columns`` in header order and sorted ``anomalies``.  Each
    anomaly is a dict with ``kind``, ``line``, ``column`` (1-based position or
    ``None``), ``name`` and ``message``.
    """
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    report: dict = {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "anomalies": [],
    }
    rows = _read_rows(text, delimiter)
    if not rows:
        return report

    header_line, raw_header = rows[0]
    header = [name.strip() for name in raw_header]
    data = rows[1:]
    width = len(header)
    anomalies = []

    def add(kind: str, line: int | None, column: int | None, name: str | None, message: str) -> None:
        anomalies.append({"kind": kind, "line": line, "column": column, "name": name, "message": message})

    positions: dict[str, list[int]] = {}
    for position, name in enumerate(header, start=1):
        positions.setdefault(name, []).append(position)
    for name, found in positions.items():
        if len(found) > 1:
            add("duplicate_header", header_line, found[0], name,
                f"header {name!r} appears in columns {', '.join(map(str, found))}")

    for line, fields in data:
        if len(fields) != width:
            add("ragged_row", line, None, None, f"expected {width} fields, found {len(fields)}")

    columns = []
    for position, name in enumerate(header, start=1):
        cells = [(line, fields[position - 1].strip() if position <= len(fields) else "") for line, fields in data]
        profile, drift = _profile_column(position, name, cells, len(data))
        columns.append(profile)
        if data and profile["null_rate"] >= null_threshold:
            add("high_null", None, position, name,
                f"null rate {profile['null_rate']} is at least {null_threshold}")
        for line, value in drift:
            add("type_drift", line, position, name,
                f"value {value!r} is {_classify(value)}, expected {profile['type']}")

    anomalies.sort(key=lambda a: (a["line"] or 0, a["column"] or 0, _ANOMALY_ORDER.index(a["kind"])))
    report.update(header_line=header_line, row_count=len(data), columns=columns, anomalies=anomalies)
    return report
