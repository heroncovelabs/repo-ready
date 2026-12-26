"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

The first non-blank record is the header; every later non-blank record is a
data row.  Blank lines are skipped.  Parsing uses only :mod:`csv` from the
standard library.  The delimiter is sniffed among ``,``, ``;``, tab and ``|``
(falling back to ``,``) unless one is passed explicitly.

Value types
-----------
Each field is stripped of surrounding whitespace and classified as:

``null``
    Empty, or one of ``null``, ``none``, ``na``, ``n/a`` (case-insensitive).
    Missing trailing fields of a short row also count as null.
``bool``
    ``true`` or ``false`` (case-insensitive).
``int``
    Optional sign followed by decimal digits.
``float``
    A finite decimal or exponent number that is not an ``int``.
``iso_date``
    A valid calendar date written as ``YYYY-MM-DD``.
``string``
    Anything else.

A column's ``type`` is the most common non-null value type, where ``int``
values count towards ``float`` when the column also holds floats.  Ties go
to the more general type (``string`` > ``iso_date`` > ``bool`` > ``float`` >
``int``).  A column with no non-null values is typed ``string``.  ``min`` and
``max`` are computed over the values matching the column type: numerically
for numbers, chronologically (as ISO strings) for dates, ``false`` < ``true``
for booleans and lexicographically for strings.

Anomalies
---------
``ragged_rows``
    Data rows whose field count differs from the header's.
``duplicate_headers``
    Header names (after stripping) used by more than one column.
``high_null_columns``
    Columns whose null rate is at least ``null_threshold``.
``type_drift``
    Non-null values whose type does not match their column's type.

Line numbers are 1-based physical lines where the record starts, so quoted
fields spanning several lines are handled.  Column positions are 1-based.
The report contains only JSON-serializable values; columns are listed in
header order and anomalies are sorted by line, then column position.
"""

import csv
import io
import math
import re
from collections import Counter
from datetime import date

__all__ = ["NULL_TOKENS", "TYPES", "classify_value", "profile_csv"]

NULL_TOKENS = frozenset({"", "null", "none", "na", "n/a"})
# Ordered from most specific to most general; also the tie-break order.
TYPES = ("int", "float", "bool", "iso_date", "string")

_CANDIDATE_DELIMITERS = ",;\t|"
_SNIFF_SAMPLE = 65536
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def classify_value(value: str) -> str:
    """Return the type of one raw field: ``null`` or one of :data:`TYPES`."""
    text = value.strip()
    lowered = text.lower()
    if lowered in NULL_TOKENS:
        return "null"
    if lowered in ("true", "false"):
        return "bool"
    if _INT_RE.fullmatch(text):
        return "int"
    if _FLOAT_RE.fullmatch(text) and math.isfinite(float(text)):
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
        return csv.Sniffer().sniff(text[:_SNIFF_SAMPLE], delimiters=_CANDIDATE_DELIMITERS).delimiter
    except csv.Error:
        return ","


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    previous_line = 0
    for fields in reader:
        if fields:
            records.append((previous_line + 1, fields))
        previous_line = reader.line_num
    return records


def _column_type(counts: Counter) -> str:
    if counts["float"] and counts["int"]:
        counts = counts.copy()
        counts["float"] += counts.pop("int")
    if not counts:
        return "string"
    return max(counts, key=lambda kind: (counts[kind], TYPES.index(kind)))


def _matches(kind: str, column_type: str) -> bool:
    return kind == column_type or (kind == "int" and column_type == "float")


def _typed(value: str, column_type: str):
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return value.lower() == "true"
    return value


def _profile_column(position: int, name: str, cells: list[tuple[int, str, str]], row_count: int) -> tuple[dict, list[dict]]:
    """Profile one column from its ``(line, value, kind)`` cells."""
    non_null = [cell for cell in cells if cell[2] != "null"]
    column_type = _column_type(Counter(kind for _, _, kind in non_null))
    bounds = [_typed(value, column_type) for _, value, kind in non_null if _matches(kind, column_type)]
    null_count = row_count - len(non_null)
    profile = {
        "position": position,
        "name": name,
        "type": column_type,
        "null_count": null_count,
        "null_rate": round(null_count / row_count, 4) if row_count else 0.0,
        "distinct_count": len({value for _, value, _ in non_null}),
        "min": min(bounds) if bounds else None,
        "max": max(bounds) if bounds else None,
    }
    drift = [
        {"line": line, "position": position, "column": name, "value": value, "expected": column_type, "actual": kind}
        for line, value, kind in non_null
        if not _matches(kind, column_type)
    ]
    return profile, drift


def profile_csv(text: str, *, delimiter: str | None = None, null_threshold: float = 0.5) -> dict:
    """Profile CSV ``text`` and detect data-quality anomalies.

    Args:
        text: The CSV document.  Its first non-blank record is the header.
        delimiter: Field delimiter (a single character); sniffed when ``None``.
        null_threshold: Null rate (between ``0`` and ``1``) at or above which a
            column is reported in ``high_null_columns``.

    Returns:
        A dict with ``dialect`` (``delimiter``), ``header`` (names in order),
        ``header_line``, ``row_count``, ``columns`` (one profile per header
        column, in order) and ``anomalies`` (``ragged_rows``,
        ``duplicate_headers``, ``high_null_columns`` and ``type_drift``), as
        described in the module docstring.
    """
    if delimiter is not None and (not isinstance(delimiter, str) or len(delimiter) != 1):
        raise ValueError(f"delimiter must be a single character, got {delimiter!r}")
    if not 0 <= null_threshold <= 1:
        raise ValueError(f"null_threshold must be between 0 and 1, got {null_threshold!r}")

    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    records = _read_records(text, delimiter)
    anomalies = {"ragged_rows": [], "duplicate_headers": [], "high_null_columns": [], "type_drift": []}
    report = {
        "dialect": {"delimiter": delimiter},
        "header": [],
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "anomalies": anomalies,
    }
    if not records:
        return report

    header_line, raw_header = records[0]
    header = [name.strip() for name in raw_header]
    rows = records[1:]
    report.update(header=header, header_line=header_line, row_count=len(rows))

    positions: dict[str, list[int]] = {}
    for position, name in enumerate(header, start=1):
        positions.setdefault(name, []).append(position)
    for name, found in positions.items():
        if len(found) > 1:
            anomalies["duplicate_headers"].append({"line": header_line, "name": name, "positions": found})

    columns: list[list[tuple[int, str, str]]] = [[] for _ in header]
    for line, fields in rows:
        if len(fields) != len(header):
            anomalies["ragged_rows"].append({"line": line, "expected": len(header), "actual": len(fields)})
        for cells, field in zip(columns, fields):
            value = field.strip()
            cells.append((line, value, classify_value(value)))

    for position, (name, cells) in enumerate(zip(header, columns), start=1):
        profile, drift = _profile_column(position, name, cells, len(rows))
        report["columns"].append(profile)
        anomalies["type_drift"].extend(drift)
        if rows and profile["null_count"] / len(rows) >= null_threshold:
            anomalies["high_null_columns"].append(
                {"position": position, "column": name, "null_rate": profile["null_rate"]}
            )

    anomalies["type_drift"].sort(key=lambda item: (item["line"], item["position"]))
    return report
