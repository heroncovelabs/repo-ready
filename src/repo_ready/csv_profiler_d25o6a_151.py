"""Profile CSV text and detect data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard :mod:`csv` module and
returns a JSON-serializable report describing the dialect, the schema of
every column and any anomalies found.

Dialect
-------
Unless ``delimiter`` is given, the delimiter is sniffed from the first
lines of the text among ``,``, ``;``, tab and ``|``; comma is used when
sniffing is inconclusive.  The quote character is always ``"``.

Schema
------
The first non-blank record is the header; blank lines are ignored.  Every
cell is stripped and classified as one of:

``null``
    empty, or (case-insensitively) ``na``, ``n/a``, ``null`` or ``none``.
``bool``
    ``true``, ``false``, ``yes`` or ``no`` (case-insensitive).
``int``
    an optionally signed run of decimal digits.
``float``
    a finite decimal number with a fraction or exponent.
``iso_date``
    a valid calendar date written ``YYYY-MM-DD``.
``string``
    anything else.

When a column holds both ints and floats, its ints count as floats.  The
column type is then the most common kind among its non-null cells, ties
going to the kind seen first; a column with no non-null cells is a
``string`` column.  Missing cells in short rows count as nulls.

Per column the report gives the 1-based ``position``, ``name``, ``type``,
``null_count``, ``null_rate`` (rounded to 6 places), ``distinct_count`` of
non-null values and ``min``/``max`` bounds over the cells matching the
column type (numbers for ``int``/``float``, booleans for ``bool``, strings
for ``iso_date`` and ``string``), or ``None`` when there are none.

Anomalies
---------
``duplicate_headers``
    a header name repeated in a later column.
``ragged_rows``
    a record whose field count differs from the header's.
``high_null_columns``
    a column whose ``null_rate`` is at least ``high_null_threshold``.
``type_drift``
    a non-null cell whose kind differs from its column type.

Line numbers are 1-based physical lines where the record starts, so quoted
fields spanning several lines are handled.  Columns are listed in header
order and anomalies are sorted by line, then column position.
"""

import csv
import io
import math
import re
from collections import Counter
from datetime import date

__all__ = ["NULL_TOKENS", "profile_csv"]

NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})

_TRUE_TOKENS = frozenset({"true", "yes"})
_FALSE_TOKENS = frozenset({"false", "no"})
_SNIFF_DELIMITERS = ",;\t|"
_SNIFF_SAMPLE_LINES = 20

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _classify(value: str) -> str:
    """Return the kind of a stripped cell value."""
    lowered = value.lower()
    if lowered in NULL_TOKENS:
        return "null"
    if lowered in _TRUE_TOKENS or lowered in _FALSE_TOKENS:
        return "bool"
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value) and math.isfinite(float(value)):
        return "float"
    if _DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _convert(value: str, kind: str) -> object:
    """Convert a cell of the given kind to its comparable bound value."""
    if kind == "int":
        return int(value)
    if kind == "float":
        return float(value)
    if kind == "bool":
        return value.lower() in _TRUE_TOKENS
    return value


def _sniff_delimiter(text: str) -> str:
    sample = "\n".join(text.splitlines()[:_SNIFF_SAMPLE_LINES])
    try:
        return csv.Sniffer().sniff(sample, delimiters=_SNIFF_DELIMITERS).delimiter
    except csv.Error:
        return ","


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, quotechar='"')
    records = []
    next_line = 1
    for fields in reader:
        if fields:
            records.append((next_line, fields))
        next_line = reader.line_num + 1
    return records


def _column_type(kinds: list[str]) -> str:
    counts = Counter(kinds)
    if not counts:
        return "string"
    best = max(counts.values())
    return next(kind for kind in counts if counts[kind] == best)


def _profile_column(
    position: int, name: str, cells: list[tuple[int, str]], row_count: int
) -> tuple[dict, list[dict]]:
    """Profile one column given its ``(line, stripped value)`` cells."""
    classified = [(line, value, _classify(value)) for line, value in cells]
    present = [item for item in classified if item[2] != "null"]
    if {"int", "float"} <= {kind for _, _, kind in present}:
        present = [
            (line, value, "float" if kind == "int" else kind) for line, value, kind in present
        ]
    column_type = _column_type([kind for _, _, kind in present])

    drift = []
    bounds = []
    for line, value, kind in present:
        if kind == column_type:
            bounds.append(_convert(value, kind))
        else:
            drift.append(
                {
                    "line": line,
                    "position": position,
                    "name": name,
                    "expected": column_type,
                    "found": kind,
                    "value": value,
                }
            )

    null_count = row_count - len(present)
    profile = {
        "position": position,
        "name": name,
        "type": column_type,
        "null_count": null_count,
        "null_rate": round(null_count / row_count, 6) if row_count else 0.0,
        "distinct_count": len({value for _, value, _ in present}),
        "min": min(bounds) if bounds else None,
        "max": max(bounds) if bounds else None,
    }
    return profile, drift


def profile_csv(
    text: str, *, delimiter: str | None = None, high_null_threshold: float = 0.5
) -> dict:
    """Profile CSV ``text`` and return a JSON-serializable report."""
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    records = _read_records(text, delimiter)

    anomalies: dict[str, list[dict]] = {
        "duplicate_headers": [],
        "ragged_rows": [],
        "high_null_columns": [],
        "type_drift": [],
    }
    report = {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header": [],
        "row_count": 0,
        "columns": [],
        "anomalies": anomalies,
    }
    if not records:
        return report

    header_line, raw_header = records[0]
    header = [name.strip() for name in raw_header]
    rows = records[1:]
    report["header"] = header
    report["row_count"] = len(rows)

    first_position: dict[str, int] = {}
    for position, name in enumerate(header, start=1):
        if name in first_position:
            anomalies["duplicate_headers"].append(
                {
                    "line": header_line,
                    "position": position,
                    "name": name,
                    "first_position": first_position[name],
                }
            )
        else:
            first_position[name] = position

    for line, fields in rows:
        if len(fields) != len(header):
            anomalies["ragged_rows"].append(
                {"line": line, "expected": len(header), "found": len(fields)}
            )

    for index, name in enumerate(header):
        cells = [(line, fields[index].strip()) for line, fields in rows if index < len(fields)]
        profile, drift = _profile_column(index + 1, name, cells, len(rows))
        report["columns"].append(profile)
        anomalies["type_drift"].extend(drift)
        if rows and profile["null_rate"] >= high_null_threshold:
            anomalies["high_null_columns"].append(
                {"position": index + 1, "name": name, "null_rate": profile["null_rate"]}
            )

    anomalies["type_drift"].sort(key=lambda item: (item["line"], item["position"]))
    return report
