"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module and returns a JSON-serializable report.  The first non-blank record is
the header; every later non-blank record is a data row.  Blank lines are
skipped but still count towards line numbers, and a quoted field spanning
several physical lines is reported at the line where its record starts.  All
line numbers are 1-based.

Dialect
-------
When ``delimiter`` is not given it is sniffed from the text among ``,``,
``;``, tab and ``|``, falling back to ``,`` when sniffing fails.

Types
-----
Each non-null cell (surrounding whitespace stripped) is classified as the
first matching kind:

``int``       optional sign followed by ASCII digits, e.g. ``-42``
``float``     decimal or exponent notation, e.g. ``3.5``, ``.5``, ``1e3``
``bool``      ``true`` or ``false`` in any letter case
``iso_date``  a valid calendar date written ``YYYY-MM-DD``
``string``    anything else

A cell is null when its stripped, lower-cased text is in ``null_tokens``
(by default empty, ``na``, ``n/a``, ``null``, ``none`` and ``nan``) or when a
short row has no cell for the column.

A column's type is the kind with the most non-null cells; when a column holds
both ints and floats, the ints count as floats.  Ties go to the earlier kind
in the list above, and a column without non-null cells is ``string``.  A
``string`` column accepts every value; in any other column, each cell that
does not conform is a type-drift anomaly.

``min`` and ``max`` are computed over conforming cells: numerically for
``int`` and ``float``, ``False < True`` for ``bool``, and lexicographically
for ``iso_date`` (which is chronological) and ``string``.  They are ``None``
when there are no conforming cells.  ``distinct_count`` counts distinct
stripped non-null texts.

Anomalies
---------
``ragged_rows``        data rows whose cell count differs from the header's
``duplicate_headers``  header names used by more than one column
``high_null_columns``  columns whose null rate is at least
                       ``high_null_threshold`` (only when there are rows)
``type_drift``         cells that do not conform to their column's type

Columns are always listed in header order and anomaly lists are sorted by
line and then column index, so equal input yields an identical report.
"""

import csv
import io
import re
from datetime import date

__all__ = ["DEFAULT_NULL_TOKENS", "TYPES", "profile_csv"]

TYPES = ("int", "float", "bool", "iso_date", "string")

DEFAULT_NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none", "nan"})

_SNIFF_DELIMITERS = ",;\t|"
_SNIFF_SAMPLE_CHARS = 65536

_INT_RE = re.compile(r"[+-]?[0-9]+")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+\.[0-9]*|\.[0-9]+|[0-9]+)(?:[eE][+-]?[0-9]+)?")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


def _classify(value: str) -> str:
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value):
        return "float"
    if value.lower() in ("true", "false"):
        return "bool"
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


def _conforms(kind: str, column_type: str) -> bool:
    return column_type in (kind, "string") or (column_type == "float" and kind == "int")


def _resolve_type(type_counts: dict[str, int]) -> str:
    scores = dict(type_counts)
    if scores["float"]:
        scores["float"] += scores["int"]
        scores["int"] = 0
    if not any(scores.values()):
        return "string"
    return max(TYPES, key=lambda kind: (scores[kind], -TYPES.index(kind)))


def _sniff_delimiter(text: str) -> str:
    try:
        dialect = csv.Sniffer().sniff(text[:_SNIFF_SAMPLE_CHARS], delimiters=_SNIFF_DELIMITERS)
    except csv.Error:
        return ","
    return dialect.delimiter


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, cells)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    start = 1
    for cells in reader:
        if len(cells) > 1 or (cells and cells[0].strip()):
            records.append((start, [cell.strip() for cell in cells]))
        start = reader.line_num + 1
    return records


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    null_tokens: frozenset[str] = DEFAULT_NULL_TOKENS,
    high_null_threshold: float = 0.5,
) -> dict:
    """Profile ``text`` and return a deterministic, JSON-serializable report."""
    if not 0.0 <= high_null_threshold <= 1.0:
        raise ValueError("high_null_threshold must be between 0 and 1")
    nulls = frozenset(token.strip().lower() for token in null_tokens)
    if delimiter is None:
        delimiter = _sniff_delimiter(text)

    records = _read_records(text, delimiter)
    header_line, header = records[0] if records else (None, [])
    rows = records[1:]
    width = len(header)

    ragged_rows = [
        {"line": line, "expected": width, "actual": len(cells)}
        for line, cells in rows
        if len(cells) != width
    ]

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header):
        positions.setdefault(name, []).append(index)
    duplicate_headers = [
        {"line": header_line, "name": name, "columns": indexes}
        for name, indexes in positions.items()
        if len(indexes) > 1
    ]

    columns = []
    high_null_columns = []
    type_drift = []
    for index, name in enumerate(header):
        cells = [(line, row[index]) for line, row in rows if index < len(row)]
        present = [(line, value, _classify(value)) for line, value in cells if value.lower() not in nulls]
        type_counts = dict.fromkeys(TYPES, 0)
        for _, _, kind in present:
            type_counts[kind] += 1
        column_type = _resolve_type(type_counts)

        values = []
        for line, value, kind in present:
            if _conforms(kind, column_type):
                values.append(_convert(value, column_type))
            else:
                type_drift.append(
                    {
                        "line": line,
                        "column": index,
                        "name": name,
                        "value": value,
                        "expected": column_type,
                        "actual": kind,
                    }
                )

        null_count = len(rows) - len(present)
        null_rate = null_count / len(rows) if rows else 0.0
        if rows and null_rate >= high_null_threshold:
            high_null_columns.append({"column": index, "name": name, "null_rate": null_rate})
        columns.append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({value for _, value, _ in present}),
                "min": min(values) if values else None,
                "max": max(values) if values else None,
                "type_counts": type_counts,
            }
        )

    type_drift.sort(key=lambda item: (item["line"], item["column"]))
    return {
        "dialect": {"delimiter": delimiter},
        "header_line": header_line,
        "row_count": len(rows),
        "column_count": width,
        "columns": columns,
        "anomalies": {
            "ragged_rows": ragged_rows,
            "duplicate_headers": duplicate_headers,
            "high_null_columns": high_null_columns,
            "type_drift": type_drift,
        },
    }
