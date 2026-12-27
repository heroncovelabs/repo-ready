"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module and returns a JSON-serializable report.  The first non-blank record is
the header; every later non-blank record is a data row.  Blank lines are
skipped but still counted, so every line number in the report is the exact
1-based physical line on which a record starts (quoted fields may span
several lines).

Dialect
-------
When ``delimiter`` is ``None`` it is chosen from ``,``, ``;``, tab and ``|``
as the candidate that splits the header record into the most fields; ties go
to the earlier candidate, so the choice is deterministic.

Value types
-----------
After stripping surrounding whitespace, a cell is *null* when it is empty or
one of ``null``, ``na`` or ``n/a`` (case-insensitive).  Otherwise it is
classified, in order, as:

``int``
    Optional sign followed by digits, e.g. ``-42``.
``float``
    Decimal or exponent notation, e.g. ``3.5``, ``.5`` or ``1e3``.
``bool``
    ``true``, ``false``, ``yes`` or ``no`` (case-insensitive).
``iso_date``
    A valid calendar date written as ``YYYY-MM-DD``.
``string``
    Anything else.

Column type
-----------
A column whose non-null values are all ``int`` is ``int``; a mix of ``int``
and ``float`` is ``float``.  Otherwise the column takes its most common value
type (ties go to the earlier type in the list above), with ``int`` values
counting towards ``float``.  A column without non-null values is ``string``.
``min`` and ``max`` are computed over the values that conform to the column
type: numbers for ``int``/``float``, ``false < true`` for ``bool``, and the
raw text for ``iso_date`` and ``string``.

Anomalies
---------
``ragged_row``
    A data row whose field count differs from the header.  Missing cells are
    treated as null and extra cells are ignored when profiling.
``duplicate_header``
    A header name already used by an earlier column; reported at each
    repeated occurrence.
``high_null``
    A column whose null rate exceeds ``null_threshold``; reported on the
    header line and listing the null cell lines in ``lines``.
``type_drift``
    A non-null cell whose type does not conform to a non-``string`` column
    type.

Anomalies are dicts with ``kind``, ``line``, ``column`` (name or ``None``),
``column_index`` (0-based or ``None``) and ``message``, sorted by line,
column index and kind.  Columns are listed in header order.
"""

import csv
import datetime
import io
import re
from collections import Counter

TYPE_ORDER = ("int", "float", "bool", "iso_date", "string")
NULL_TOKENS = frozenset({"", "null", "na", "n/a"})
BOOL_TOKENS = {"true": True, "yes": True, "false": False, "no": False}
DELIMITER_CANDIDATES = (",", ";", "\t", "|")
DEFAULT_NULL_THRESHOLD = 0.5

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def classify_value(text: str) -> str | None:
    """Return the type name of one cell, or ``None`` when it is null."""
    value = text.strip()
    lowered = value.lower()
    if lowered in NULL_TOKENS:
        return None
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value):
        return "float"
    if lowered in BOOL_TOKENS:
        return "bool"
    if _DATE_RE.fullmatch(value):
        try:
            datetime.date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Parse ``text`` into ``(start_line, fields)`` pairs, skipping blank lines."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    previous_line = 0
    for fields in reader:
        start_line = previous_line + 1
        previous_line = reader.line_num
        if fields:
            records.append((start_line, fields))
    return records


def _sniff_delimiter(text: str) -> str:
    best, best_width = DELIMITER_CANDIDATES[0], 0
    for candidate in DELIMITER_CANDIDATES:
        records = _read_records(text, candidate)
        width = len(records[0][1]) if records else 0
        if width > best_width:
            best, best_width = candidate, width
    return best


def _column_type(type_counts: Counter) -> str:
    if not type_counts:
        return "string"
    if set(type_counts) <= {"int", "float"}:
        return "float" if "float" in type_counts else "int"
    merged = Counter(type_counts)
    if "float" in merged:
        merged["float"] += merged.pop("int", 0)
    return min(merged, key=lambda name: (-merged[name], TYPE_ORDER.index(name)))


def _conforms(value_type: str, column_type: str) -> bool:
    return (
        column_type == "string"
        or value_type == column_type
        or (value_type == "int" and column_type == "float")
    )


def _typed_value(value: str, column_type: str) -> int | float | bool | str:
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return BOOL_TOKENS[value.lower()]
    return value


def _anomaly(
    kind: str, line: int, column: str | None, index: int | None, message: str
) -> dict:
    return {
        "kind": kind,
        "line": line,
        "column": column,
        "column_index": index,
        "message": message,
    }


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    null_threshold: float = DEFAULT_NULL_THRESHOLD,
) -> dict:
    """Profile CSV ``text`` and return a deterministic JSON-serializable report."""
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    records = _read_records(text, delimiter)
    header_line, header = records[0] if records else (None, [])
    rows = records[1:]
    width = len(header)
    anomalies = []

    seen: set[str] = set()
    for index, name in enumerate(header):
        if name in seen:
            anomalies.append(
                _anomaly(
                    "duplicate_header",
                    header_line,
                    name,
                    index,
                    f"header name {name!r} is repeated at column {index}",
                )
            )
        seen.add(name)

    for line, fields in rows:
        if len(fields) != width:
            anomalies.append(
                _anomaly(
                    "ragged_row",
                    line,
                    None,
                    None,
                    f"row has {len(fields)} fields, header has {width}",
                )
            )

    columns = []
    for index, name in enumerate(header):
        cells = []
        for line, fields in rows:
            value = fields[index].strip() if index < len(fields) else ""
            cells.append((line, value, classify_value(value)))
        null_lines = [line for line, _, value_type in cells if value_type is None]
        present = [cell for cell in cells if cell[2] is not None]
        column_type = _column_type(Counter(value_type for _, _, value_type in present))
        conforming = []
        for line, value, value_type in present:
            if _conforms(value_type, column_type):
                conforming.append(_typed_value(value, column_type))
            else:
                anomalies.append(
                    _anomaly(
                        "type_drift",
                        line,
                        name,
                        index,
                        f"value {value!r} is {value_type}, column is {column_type}",
                    )
                )
        null_rate = round(len(null_lines) / len(rows), 6) if rows else 0.0
        if null_rate > null_threshold:
            anomalies.append(
                _anomaly(
                    "high_null",
                    header_line,
                    name,
                    index,
                    f"null rate {null_rate} exceeds {null_threshold}",
                )
                | {"lines": null_lines}
            )
        columns.append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "count": len(present),
                "null_count": len(null_lines),
                "null_rate": null_rate,
                "distinct_count": len({value for _, value, _ in present}),
                "min": min(conforming) if conforming else None,
                "max": max(conforming) if conforming else None,
            }
        )

    anomalies.sort(
        key=lambda item: (
            item["line"],
            -1 if item["column_index"] is None else item["column_index"],
            item["kind"],
        )
    )
    return {
        "dialect": {
            "delimiter": delimiter,
            "quotechar": '"',
            "header_line": header_line,
        },
        "header": header,
        "row_count": len(rows),
        "columns": columns,
        "anomalies": anomalies,
    }
