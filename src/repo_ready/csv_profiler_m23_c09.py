"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` reads CSV text with the standard library :mod:`csv`
module.  The delimiter is sniffed among ``,``, ``;``, tab and ``|`` (falling
back to ``,``) unless one is given explicitly.  The first non-blank record is
the header; blank lines are skipped but still counted for line numbers.

Every non-null cell is classified, after stripping surrounding whitespace, as
one of ``bool`` (``true``/``false``), ``int``, ``float``, ``iso_date``
(``YYYY-MM-DD``) or ``string``.  Empty cells and ``null``, ``none``, ``na``
and ``n/a`` (case-insensitive) are nulls, as are cells missing from short
rows.  A column's type is the most common cell type (ties go to the earlier
type in :data:`TYPES`); a column mixing only ``int`` and ``float`` is
``float``.  A column with no non-null cells is ``string``.  ``min`` and
``max`` cover cells matching the column type: numbers for ``int``/``float``,
booleans for ``bool`` and strings otherwise.

Anomalies carry the exact 1-based physical line where they occur (the first
line of a record spanning several lines; the header line for column-level
anomalies):

``ragged_row``
    A record whose field count differs from the header's.
``duplicate_header``
    A header name already used by an earlier column.
``high_null``
    A column whose null rate is at least ``high_null_threshold``.
``type_drift``
    A non-null cell whose type does not fit the column type.

The report is a plain dict of JSON-serializable values.  Columns follow
header order and anomalies are sorted by line, column position and kind, so
the same input always yields the same report.
"""

import csv
import io
import re
from collections import Counter
from datetime import date

__all__ = ["NULL_TOKENS", "TYPES", "profile_csv"]

TYPES = ("int", "float", "bool", "iso_date", "string")
NULL_TOKENS = frozenset({"", "null", "none", "na", "n/a"})

_CANDIDATE_DELIMITERS = ",;\t|"
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+(?:\.\d*)?[eE][+-]?\d+|\.\d+[eE][+-]?\d+)")
_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_KIND_ORDER = {"duplicate_header": 0, "ragged_row": 1, "high_null": 2, "type_drift": 3}


def _is_null(value: str) -> bool:
    return value.lower() in NULL_TOKENS


def _classify(value: str) -> str:
    """Return the type name of a stripped, non-null cell value."""
    if value.lower() in ("true", "false"):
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


def _column_type(type_counts: Counter) -> str:
    if not type_counts:
        return "string"
    if set(type_counts) == {"int", "float"}:
        return "float"
    return max(TYPES, key=lambda name: (type_counts[name], -TYPES.index(name)))


def _fits(cell_type: str, column_type: str) -> bool:
    return cell_type == column_type or (cell_type == "int" and column_type == "float")


def _convert(value: str, column_type: str) -> int | float | bool | str:
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return value.lower() == "true"
    return value


def _sniff_delimiter(text: str) -> str:
    try:
        return csv.Sniffer().sniff(text, delimiters=_CANDIDATE_DELIMITERS).delimiter
    except csv.Error:
        return ","


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(first_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    records = []
    previous_line = 0
    for fields in reader:
        if fields:
            records.append((previous_line + 1, fields))
        previous_line = reader.line_num
    return records


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = 0.5,
) -> dict:
    """Profile CSV ``text`` and return a deterministic report dict."""
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    records = _read_records(text, delimiter)
    report: dict = {
        "dialect": {"delimiter": delimiter},
        "header": [],
        "row_count": 0,
        "columns": [],
        "anomalies": [],
    }
    if not records:
        return report

    header_line, raw_header = records[0]
    header = [name.strip() for name in raw_header]
    rows = records[1:]
    width = len(header)
    anomalies = []

    first_position: dict[str, int] = {}
    for position, name in enumerate(header, start=1):
        if name in first_position:
            anomalies.append(
                {
                    "kind": "duplicate_header",
                    "line": header_line,
                    "column": name,
                    "position": position,
                    "first_position": first_position[name],
                }
            )
        else:
            first_position[name] = position

    for line, fields in rows:
        if len(fields) != width:
            anomalies.append(
                {
                    "kind": "ragged_row",
                    "line": line,
                    "expected_fields": width,
                    "actual_fields": len(fields),
                }
            )

    columns = []
    for index, name in enumerate(header):
        cells = []
        null_count = 0
        for line, fields in rows:
            value = fields[index].strip() if index < len(fields) else ""
            if _is_null(value):
                null_count += 1
            else:
                cells.append((line, value, _classify(value)))

        type_counts = Counter(cell_type for _, _, cell_type in cells)
        column_type = _column_type(type_counts)
        bounds = []
        for line, value, cell_type in cells:
            if _fits(cell_type, column_type):
                bounds.append(_convert(value, column_type))
            else:
                anomalies.append(
                    {
                        "kind": "type_drift",
                        "line": line,
                        "column": name,
                        "position": index + 1,
                        "expected": column_type,
                        "actual": cell_type,
                        "value": value,
                    }
                )

        null_rate = round(null_count / len(rows), 6) if rows else 0.0
        if rows and null_rate >= high_null_threshold:
            anomalies.append(
                {
                    "kind": "high_null",
                    "line": header_line,
                    "column": name,
                    "position": index + 1,
                    "null_rate": null_rate,
                }
            )

        columns.append(
            {
                "name": name,
                "position": index + 1,
                "type": column_type,
                "type_counts": {t: type_counts[t] for t in TYPES if type_counts[t]},
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({value for _, value, _ in cells}),
                "min": min(bounds) if bounds else None,
                "max": max(bounds) if bounds else None,
            }
        )

    anomalies.sort(key=lambda a: (a["line"], a.get("position", 0), _KIND_ORDER[a["kind"]]))
    report.update(header=header, row_count=len(rows), columns=columns, anomalies=anomalies)
    return report
