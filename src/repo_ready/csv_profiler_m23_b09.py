"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard :mod:`csv` module.  The
first non-blank record is the header; every later non-blank record is a data
row.  Blank lines are ignored.  Line numbers are 1-based physical lines of the
input, and a record spanning several lines (a quoted newline) is reported at
the line where it starts.

Dialect
-------
Unless ``delimiter`` is given, :class:`csv.Sniffer` chooses among ``,``,
``;``, tab and ``|``; when it cannot decide the delimiter is ``,``.

Schema
------
Cells are stripped of surrounding whitespace.  A cell is null when it
matches one of ``null_tokens`` case-insensitively (by default empty,
``null``, ``none``, ``na``, ``n/a`` and ``nan``); cells missing from a short
row are null too.  Every other cell has one of these kinds:

``int``       optional sign followed by digits
``float``     decimal or exponent notation (``1.5``, ``-2e3``)
``bool``      ``true`` or ``false``, case-insensitively
``iso_date``  a valid calendar date written ``YYYY-MM-DD``
``string``    anything else

A column whose cells are both ``int`` and ``float`` treats the ints as
floats.  The column type is the most frequent kind, ties going to the kind
listed first above; a column with no non-null cells is ``string``.
``min``/``max`` cover the cells that match the column type and are numbers
for ``int``/``float``, booleans for ``bool`` and strings otherwise.
``distinct_count`` counts distinct non-null cell texts.

Anomalies
---------
``ragged_rows``        rows whose field count differs from the header's
``duplicate_headers``  header names used by more than one column
``high_null_columns``  columns whose null rate exceeds ``high_null_threshold``
``type_drift``         non-null cells whose kind does not match the column type

The report is a plain dict of JSON-serializable values.  Columns and
per-column anomalies follow column order; row anomalies are sorted by line
and then column position.  Column positions are 1-based.
"""

import csv
import io
import re
from collections import Counter
from datetime import date

__all__ = ["DEFAULT_NULL_TOKENS", "TYPES", "profile_csv"]

TYPES = ("int", "float", "bool", "iso_date", "string")
DEFAULT_NULL_TOKENS = frozenset({"", "null", "none", "na", "n/a", "nan"})

_CANDIDATE_DELIMITERS = ",;\t|"
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+(?:\.\d*)?[eE][+-]?\d+|\.\d+[eE][+-]?\d+)")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _kind(value: str) -> str:
    """Return the kind of a non-null, stripped cell."""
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


def _matches(kind: str, column_type: str) -> bool:
    return kind == column_type or (kind == "int" and column_type == "float")


def _convert(value: str, column_type: str) -> int | float | bool | str:
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return value.lower() == "true"
    return value


def _sniff_dialect(text: str) -> type[csv.Dialect] | csv.Dialect:
    try:
        return csv.Sniffer().sniff(text, delimiters=_CANDIDATE_DELIMITERS)
    except csv.Error:
        return csv.excel


def _read_records(text: str, dialect: type[csv.Dialect] | csv.Dialect, delimiter: str | None):
    """Yield ``(start_line, fields)`` for every non-blank record."""
    options = {"delimiter": delimiter} if delimiter is not None else {}
    reader = csv.reader(io.StringIO(text, newline=""), dialect, **options)
    previous_line = 0
    for fields in reader:
        start_line = previous_line + 1
        previous_line = reader.line_num
        if fields and any(field.strip() for field in fields):
            yield start_line, fields


def _profile_column(name: str, position: int, cells: list[tuple[int, str | None]]) -> tuple[dict, list[dict]]:
    """Build the profile of one column and its type-drift anomalies.

    ``cells`` holds ``(line, value)`` pairs where ``value`` is ``None`` for a
    null cell and the stripped text otherwise.
    """
    kinds = [(line, value, _kind(value)) for line, value in cells if value is not None]
    counts = Counter(kind for _, _, kind in kinds)
    if counts["int"] and counts["float"]:
        counts["float"] += counts.pop("int")
    if counts:
        column_type = max(TYPES, key=lambda kind: (counts[kind], -TYPES.index(kind)))
    else:
        column_type = "string"

    drift = []
    typed_values = []
    for line, value, kind in kinds:
        if _matches(kind, column_type):
            typed_values.append(_convert(value, column_type))
        else:
            drift.append(
                {
                    "line": line,
                    "column": name,
                    "position": position,
                    "value": value,
                    "expected": column_type,
                    "found": kind,
                }
            )

    row_count = len(cells)
    null_count = row_count - len(kinds)
    profile = {
        "name": name,
        "position": position,
        "type": column_type,
        "null_count": null_count,
        "null_rate": round(null_count / row_count, 6) if row_count else 0.0,
        "distinct_count": len({value for _, value, _ in kinds}),
        "min": min(typed_values) if typed_values else None,
        "max": max(typed_values) if typed_values else None,
    }
    return profile, drift


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    null_tokens: frozenset[str] | set[str] = DEFAULT_NULL_TOKENS,
    high_null_threshold: float = 0.5,
) -> dict:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report.

    See the module docstring for the inference rules and the anomaly kinds.
    """
    nulls = {token.lower() for token in null_tokens}
    dialect = _sniff_dialect(text) if delimiter is None else csv.excel
    records = list(_read_records(text, dialect, delimiter))
    used_delimiter = delimiter if delimiter is not None else dialect.delimiter

    report: dict = {
        "dialect": {"delimiter": used_delimiter, "quotechar": dialect.quotechar},
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "anomalies": {
            "ragged_rows": [],
            "duplicate_headers": [],
            "high_null_columns": [],
            "type_drift": [],
        },
    }
    if not records:
        return report

    header_line, header = records[0]
    names = [field.strip() for field in header]
    rows = records[1:]
    anomalies = report["anomalies"]
    report["header_line"] = header_line
    report["row_count"] = len(rows)

    positions: dict[str, list[int]] = {}
    for position, name in enumerate(names, start=1):
        positions.setdefault(name, []).append(position)
    anomalies["duplicate_headers"] = [
        {"line": header_line, "name": name, "positions": found}
        for name, found in positions.items()
        if len(found) > 1
    ]

    for line, fields in rows:
        if len(fields) != len(names):
            anomalies["ragged_rows"].append({"line": line, "expected": len(names), "found": len(fields)})

    drift = []
    for index, name in enumerate(names):
        cells = []
        for line, fields in rows:
            value = fields[index].strip() if index < len(fields) else ""
            cells.append((line, None if value.lower() in nulls else value))
        profile, column_drift = _profile_column(name, index + 1, cells)
        report["columns"].append(profile)
        drift.extend(column_drift)
        if profile["null_rate"] > high_null_threshold:
            anomalies["high_null_columns"].append(
                {
                    "column": name,
                    "position": index + 1,
                    "null_rate": profile["null_rate"],
                    "lines": [line for line, value in cells if value is None],
                }
            )
    anomalies["type_drift"] = sorted(drift, key=lambda item: (item["line"], item["position"]))
    return report
