"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard :mod:`csv` module.  The
delimiter is sniffed from ``,``, ``;``, tab and ``|`` (falling back to ``,``)
unless given explicitly.  Blank lines are skipped; the first non-blank record
is the header and every later record is a data row.

Cell values are stripped before classification.  A value is *null* when it is
empty or one of ``na``, ``n/a``, ``null`` or ``none`` (case-insensitive).
Non-null values are classified as, in order of precedence:

``bool``
    ``true``, ``false``, ``yes`` or ``no`` (case-insensitive).
``int``
    An optionally signed run of decimal digits.
``float``
    A decimal number with a fraction and/or exponent, e.g. ``-1.5e3``.
``iso_date``
    A valid calendar date written ``YYYY-MM-DD``.
``string``
    Anything else.

A column's type is the candidate (``int``, ``float``, ``bool``, ``iso_date``,
``string``, ties broken in that order) matching the most non-null values,
where ``int`` values also match ``float``.  A column with no non-null values
is ``string``.  ``min`` and ``max`` are computed over matching values only:
numbers for ``int``/``float``, booleans for ``bool`` and strings otherwise.
Cells missing from short rows count as nulls; extra cells are not profiled.

Anomalies
---------
``duplicate_header``
    A header name used by more than one column (reported once per name).
``ragged_row``
    A data row whose cell count differs from the header's.
``type_drift``
    A non-null cell whose type does not match its column's type.
``high_null_column``
    A column whose null rate is greater than ``high_null_threshold``; the
    anomaly points at the header line.

Every anomaly is a dict with ``kind``, 1-based physical ``line`` (the first
line of the record, so quoted multi-line fields are handled), ``column``
(header name or ``None``) and ``message``.  Anomalies are sorted by line,
kind and column position.  Reports contain only JSON-serializable values and
are fully deterministic.
"""

import csv
import io
import re
from datetime import date

__all__ = ["NULL_TOKENS", "TYPES", "profile_csv"]

TYPES = ("int", "float", "bool", "iso_date", "string")
NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})

_SNIFF_DELIMITERS = ",;\t|"
_SNIFF_SAMPLE_CHARS = 64 * 1024
_BOOL_VALUES = {"true": True, "yes": True, "false": False, "no": False}
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+(?=[eE]))(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_KIND_ORDER = {"duplicate_header": 0, "ragged_row": 1, "type_drift": 2, "high_null_column": 3}


def _classify(value: str) -> str:
    lowered = value.lower()
    if lowered in _BOOL_VALUES:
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


def _matches(kind: str, column_type: str) -> bool:
    return kind == column_type or (kind == "int" and column_type == "float")


def _infer_type(kinds: list[str]) -> str:
    if not kinds:
        return "string"
    scores = [sum(_matches(kind, candidate) for kind in kinds) for candidate in TYPES]
    return TYPES[scores.index(max(scores))]


def _convert(value: str, column_type: str) -> object:
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return _BOOL_VALUES[value.lower()]
    return value


def _sniff_dialect(text: str, delimiter: str | None) -> tuple[str, str]:
    if delimiter is not None:
        return delimiter, '"'
    try:
        dialect = csv.Sniffer().sniff(text[:_SNIFF_SAMPLE_CHARS], delimiters=_SNIFF_DELIMITERS)
    except csv.Error:
        return ",", '"'
    return dialect.delimiter, dialect.quotechar or '"'


def _read_records(text: str, delimiter: str, quotechar: str) -> list[tuple[int, list[str]]]:
    """Return ``(first_line, cells)`` for every record that is not a blank line."""
    reader = csv.reader(io.StringIO(text), delimiter=delimiter, quotechar=quotechar)
    records = []
    last_line = 0
    for row in reader:
        if len(row) > 1 or (row and row[0].strip()):
            records.append((last_line + 1, row))
        last_line = reader.line_num
    return records


def _anomaly(kind: str, line: int, column: str | None, message: str) -> dict:
    return {"kind": kind, "line": line, "column": column, "message": message}


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = 0.5,
) -> dict:
    """Profile CSV ``text`` and return a deterministic JSON-serializable report.

    The report holds ``dialect`` (``delimiter`` and ``quotechar``),
    ``header_line`` (``None`` for empty input), ``row_count``, ``columns`` in
    header order and sorted ``anomalies``.
    """
    if not 0.0 <= high_null_threshold <= 1.0:
        raise ValueError("high_null_threshold must be between 0 and 1")
    delimiter, quotechar = _sniff_dialect(text, delimiter)
    report: dict = {
        "dialect": {"delimiter": delimiter, "quotechar": quotechar},
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "anomalies": [],
    }
    records = _read_records(text, delimiter, quotechar)
    if not records:
        return report

    (header_line, raw_header), rows = records[0], records[1:]
    header = [name.strip() for name in raw_header]
    width = len(header)
    anomalies: list[tuple[int, int, int, dict]] = []

    def add(kind: str, line: int, index: int, column: str | None, message: str) -> None:
        anomalies.append((line, _KIND_ORDER[kind], index, _anomaly(kind, line, column, message)))

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header):
        positions.setdefault(name, []).append(index)
    for name, indices in positions.items():
        if len(indices) > 1:
            columns_text = ", ".join(str(i + 1) for i in indices)
            add("duplicate_header", header_line, indices[0], name,
                f"header {name!r} is repeated in columns {columns_text}")

    cells: list[list[tuple[int, str, str]]] = [[] for _ in header]
    null_counts = [0] * width
    for line, row in rows:
        if len(row) != width:
            add("ragged_row", line, -1, None, f"expected {width} fields, found {len(row)}")
        for index in range(width):
            value = row[index].strip() if index < len(row) else ""
            if value.lower() in NULL_TOKENS:
                null_counts[index] += 1
            else:
                cells[index].append((line, value, _classify(value)))

    row_count = len(rows)
    columns = []
    for index, name in enumerate(header):
        column_cells = cells[index]
        column_type = _infer_type([kind for _, _, kind in column_cells])
        bounds = []
        for line, value, kind in column_cells:
            if _matches(kind, column_type):
                bounds.append(_convert(value, column_type))
            else:
                add("type_drift", line, index, name,
                    f"value {value!r} is {kind}, expected {column_type}")
        null_rate = round(null_counts[index] / row_count, 6) if row_count else 0.0
        if null_rate > high_null_threshold:
            add("high_null_column", header_line, index, name,
                f"null rate {null_rate} exceeds {high_null_threshold}")
        columns.append({
            "index": index + 1,
            "name": name,
            "type": column_type,
            "null_count": null_counts[index],
            "null_rate": null_rate,
            "distinct_count": len({value for _, value, _ in column_cells}),
            "min": min(bounds) if bounds else None,
            "max": max(bounds) if bounds else None,
        })

    anomalies.sort(key=lambda item: item[:3])
    report["header_line"] = header_line
    report["row_count"] = row_count
    report["columns"] = columns
    report["anomalies"] = [item[3] for item in anomalies]
    return report
