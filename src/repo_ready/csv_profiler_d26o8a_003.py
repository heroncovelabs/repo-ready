"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module.  The first non-blank record is the header; every later non-blank
record is a data row.  Blank lines are skipped but still counted, so every
reported line number is the exact 1-based physical line on which a record
starts (quoted fields may span several lines).

Dialect
-------
Unless a ``delimiter`` is given, it is sniffed from the first 64 KiB among
``,``, ``;``, ``\\t`` and ``|``, falling back to ``,`` when sniffing fails.

Value kinds
-----------
Cells are stripped of surrounding whitespace.  A cell that is empty or one of
:data:`NULL_TOKENS` (case-insensitive) is null.  Other cells are classified,
in this order, as:

``bool``      ``true`` or ``false`` (case-insensitive)
``int``       optional sign followed by digits
``float``     decimal or exponent notation (no ``nan``/``inf``)
``iso_date``  a valid calendar date written ``YYYY-MM-DD``
``string``    anything else

Column profile
--------------
A column's ``type`` is its dominant kind among non-null cells; ``int`` and
``float`` count together as ``float`` when both occur.  Ties are broken by
the order of :data:`TYPES`, and a column without non-null cells is
``string``.  ``min``/``max`` are taken over the cells matching the column
type (numbers for ``int``/``float``, booleans for ``bool``, ISO strings for
``iso_date`` and plain strings for ``string``).  ``null_rate`` is the share
of data rows whose cell is null, rounded to six places; cells missing from
short rows count as null and cells beyond the header width are ignored.

Anomalies
---------
``duplicate_header``  a header name repeated; one per repeated occurrence
``ragged_row``        a data row whose field count differs from the header
``high_null``         a column whose ``null_rate`` is at least
                      ``null_threshold``; lists the lines of its null cells
``type_drift``        a non-null cell whose kind does not fit the column type

Every anomaly has ``kind``, ``line`` and ``column`` (0-based index, or
``None`` when not tied to one); anomalies are sorted by kind (in the order
above), line and column.  The report contains only JSON-serializable values
and is fully deterministic.
"""

import csv
import io
import re
from collections import Counter
from datetime import date

__all__ = ["NULL_TOKENS", "TYPES", "classify_value", "profile_csv"]

TYPES = ("int", "float", "bool", "iso_date", "string")
NULL_TOKENS = frozenset({"", "na", "n/a", "nan", "null", "none"})

_ANOMALY_ORDER = ("duplicate_header", "ragged_row", "high_null", "type_drift")
_SNIFF_DELIMITERS = ",;\t|"
_SNIFF_SAMPLE = 65536
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+(?:\.\d*)?[eE][+-]?\d+|\.\d+[eE][+-]?\d+)")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def classify_value(value: str) -> str | None:
    """Return the kind of a raw cell, or ``None`` when it is null."""
    text = value.strip()
    if text.lower() in NULL_TOKENS:
        return None
    if text.lower() in ("true", "false"):
        return "bool"
    if _INT_RE.fullmatch(text):
        return "int"
    if _FLOAT_RE.fullmatch(text):
        return "float"
    if _DATE_RE.fullmatch(text):
        try:
            date.fromisoformat(text)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _sniff_delimiter(text: str) -> str:
    try:
        return csv.Sniffer().sniff(text[:_SNIFF_SAMPLE], delimiters=_SNIFF_DELIMITERS).delimiter
    except csv.Error:
        return ","


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    records = []
    next_line = 1
    for fields in reader:
        if fields:
            records.append((next_line, fields))
        next_line = reader.line_num + 1
    return records


def _column_type(counts: Counter) -> str:
    if not counts:
        return "string"
    merged = Counter(counts)
    if merged["int"] and merged["float"]:
        merged["float"] += merged.pop("int")
    return max(TYPES, key=lambda kind: (merged[kind], -TYPES.index(kind)))


def _fits(kind: str, column_type: str) -> bool:
    return kind == column_type or (kind == "int" and column_type == "float")


def _convert(text: str, column_type: str) -> object:
    if column_type == "int":
        return int(text)
    if column_type == "float":
        return float(text)
    if column_type == "bool":
        return text.lower() == "true"
    return text


def _profile_column(
    index: int,
    name: str,
    cells: list[tuple[int, str | None]],
    null_threshold: float,
    anomalies: list[dict],
) -> dict:
    """Profile one column given its ``(line, cell)`` pairs (``None`` = missing)."""
    kinds = []
    null_lines = []
    for line, cell in cells:
        kind = None if cell is None else classify_value(cell)
        if kind is None:
            null_lines.append(line)
        else:
            kinds.append((line, cell.strip(), kind))

    kind_counts = Counter(kind for _, _, kind in kinds)
    column_type = _column_type(kind_counts)
    values = []
    for line, text, kind in kinds:
        if _fits(kind, column_type):
            values.append(_convert(text, column_type))
        else:
            anomalies.append(
                {
                    "kind": "type_drift",
                    "line": line,
                    "column": index,
                    "name": name,
                    "value": text,
                    "expected": column_type,
                    "actual": kind,
                }
            )

    row_count = len(cells)
    null_rate = round(len(null_lines) / row_count, 6) if row_count else 0.0
    if row_count and null_rate >= null_threshold:
        anomalies.append(
            {
                "kind": "high_null",
                "line": None,
                "column": index,
                "name": name,
                "null_rate": null_rate,
                "null_lines": null_lines,
            }
        )

    return {
        "index": index,
        "name": name,
        "type": column_type,
        "type_counts": {kind: kind_counts[kind] for kind in TYPES if kind_counts[kind]},
        "null_count": len(null_lines),
        "null_rate": null_rate,
        "distinct_count": len({text for _, text, _ in kinds}),
        "min": min(values) if values else None,
        "max": max(values) if values else None,
    }


def profile_csv(text: str, *, delimiter: str | None = None, null_threshold: float = 0.5) -> dict:
    """Profile CSV ``text`` and return a deterministic JSON-serializable report.

    The report has ``dialect``, ``header_line``, ``row_count``, ``columns``
    (one profile per header position, in column order) and ``anomalies``.
    """
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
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
    anomalies: list[dict] = []

    first_seen: dict[str, int] = {}
    for index, name in enumerate(header):
        if name in first_seen:
            anomalies.append(
                {
                    "kind": "duplicate_header",
                    "line": header_line,
                    "column": index,
                    "name": name,
                    "first_column": first_seen[name],
                }
            )
        else:
            first_seen[name] = index

    width = len(header)
    for line, fields in rows:
        if len(fields) != width:
            anomalies.append(
                {
                    "kind": "ragged_row",
                    "line": line,
                    "column": None,
                    "expected_fields": width,
                    "actual_fields": len(fields),
                }
            )

    columns = []
    for index, name in enumerate(header):
        cells = [(line, fields[index] if index < len(fields) else None) for line, fields in rows]
        columns.append(_profile_column(index, name, cells, null_threshold, anomalies))

    anomalies.sort(
        key=lambda item: (
            _ANOMALY_ORDER.index(item["kind"]),
            item["line"] or 0,
            -1 if item["column"] is None else item["column"],
        )
    )
    report.update(header_line=header_line, row_count=len(rows), columns=columns, anomalies=anomalies)
    return report
