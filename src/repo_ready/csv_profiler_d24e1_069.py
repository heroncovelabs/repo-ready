"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module and returns a JSON-serializable report.

Dialect
-------
The delimiter is sniffed with :class:`csv.Sniffer` among ``,``, ``;``, tab
and ``|`` unless one is given; when sniffing fails ``,`` is used.  The quote
character is always ``"``.

Schema
------
The first non-blank record is the header; header names are stripped of
surrounding whitespace.  Completely blank lines are skipped.  Every cell is
stripped and treated as null when it is empty or matches one of the null
tokens (case-insensitive).  Cells missing from short rows are null and extra
cells in long rows are ignored.

Each non-null value is classified as the first matching type of
``int``, ``float``, ``bool`` (``true``/``false``), ``iso_date``
(``YYYY-MM-DD``) or ``string``.  A column takes the type matched by the most
values, ties going to the earlier type; ``int`` values also count as
``float``.  A column without non-null values is ``string``.  ``min`` and
``max`` are taken over the values that conform to the column type (ISO dates
and strings compare as text), and ``distinct_count`` counts distinct non-null
values.

Anomalies
---------
``ragged_rows``
    Records whose field count differs from the header's.
``duplicate_headers``
    Header names used by more than one column.
``high_null_columns``
    Columns whose null rate exceeds ``null_threshold``.
``type_drift``
    Non-null cells whose type does not conform to their column type.

Line numbers are 1-based physical lines where the record starts, so quoted
fields spanning several lines are handled.  Columns are listed in header
order and column positions are 1-based.  The report is fully deterministic.
"""

import csv
import io
import math
import re
from collections import Counter
from datetime import date

__all__ = ["COLUMN_TYPES", "DEFAULT_NULL_TOKENS", "profile_csv"]

COLUMN_TYPES = ("int", "float", "bool", "iso_date", "string")
DEFAULT_NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})

_CANDIDATE_DELIMITERS = ",;\t|"
_SNIFF_SAMPLE_SIZE = 65536
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_BOOLS = {"true": True, "false": False}


def _sniff_delimiter(text: str) -> str:
    try:
        dialect = csv.Sniffer().sniff(text[:_SNIFF_SAMPLE_SIZE], delimiters=_CANDIDATE_DELIMITERS)
    except csv.Error:
        return ","
    return dialect.delimiter


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return non-blank records paired with the 1-based line they start on."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, quotechar='"')
    records = []
    previous_line = 0
    for row in reader:
        start_line = previous_line + 1
        previous_line = reader.line_num
        if row:
            records.append((start_line, row))
    return records


def _classify(value: str) -> str:
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value) and math.isfinite(float(value)):
        return "float"
    if value.lower() in _BOOLS:
        return "bool"
    if _DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _conforms(value_type: str, column_type: str) -> bool:
    return value_type == column_type or (value_type == "int" and column_type == "float")


def _infer_type(counts: Counter) -> str:
    if not counts:
        return "string"
    return max(
        COLUMN_TYPES,
        key=lambda column_type: (
            sum(n for value_type, n in counts.items() if _conforms(value_type, column_type)),
            -COLUMN_TYPES.index(column_type),
        ),
    )


def _parse(value: str, column_type: str) -> int | float | bool | str:
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return _BOOLS[value.lower()]
    return value


def _profile_column(
    position: int,
    name: str,
    cells: list[tuple[int, str | None]],
    null_tokens: frozenset[str],
) -> tuple[dict, list[dict]]:
    """Return the profile of one column and its type-drift anomalies."""
    typed = []
    for line, cell in cells:
        value = (cell or "").strip()
        if value and value.lower() not in null_tokens:
            typed.append((line, value, _classify(value)))
    counts = Counter(value_type for _, _, value_type in typed)
    column_type = _infer_type(counts)
    conforming = [_parse(value, column_type) for _, value, value_type in typed if _conforms(value_type, column_type)]
    null_count = len(cells) - len(typed)
    profile = {
        "position": position,
        "name": name,
        "type": column_type,
        "count": len(cells),
        "null_count": null_count,
        "null_rate": round(null_count / len(cells), 6) if cells else 0.0,
        "distinct_count": len({value for _, value, _ in typed}),
        "min": min(conforming, default=None),
        "max": max(conforming, default=None),
        "type_counts": {value_type: counts[value_type] for value_type in COLUMN_TYPES if counts[value_type]},
    }
    drift = [
        {
            "line": line,
            "column": name,
            "position": position,
            "expected": column_type,
            "actual": value_type,
            "value": value,
        }
        for line, value, value_type in typed
        if not _conforms(value_type, column_type)
    ]
    return profile, drift


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    null_tokens: frozenset[str] = DEFAULT_NULL_TOKENS,
    null_threshold: float = 0.5,
) -> dict:
    """Profile CSV ``text`` and return a deterministic JSON-serializable report."""
    if not 0.0 <= null_threshold <= 1.0:
        raise ValueError(f"null_threshold must be between 0 and 1, got {null_threshold!r}")
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    tokens = frozenset(token.lower() for token in null_tokens)
    records = _read_records(text, delimiter)
    report = {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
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
    names = [cell.strip() for cell in header]
    rows = records[1:]
    anomalies = report["anomalies"]
    report["header_line"] = header_line
    report["row_count"] = len(rows)

    anomalies["ragged_rows"] = [
        {"line": line, "expected": len(names), "actual": len(row)} for line, row in rows if len(row) != len(names)
    ]

    positions_by_name: dict[str, list[int]] = {}
    for position, name in enumerate(names, start=1):
        positions_by_name.setdefault(name, []).append(position)
    anomalies["duplicate_headers"] = [
        {"line": header_line, "name": name, "positions": positions}
        for name, positions in positions_by_name.items()
        if len(positions) > 1
    ]

    drift = []
    for index, name in enumerate(names):
        cells = [(line, row[index] if index < len(row) else None) for line, row in rows]
        profile, column_drift = _profile_column(index + 1, name, cells, tokens)
        report["columns"].append(profile)
        drift.extend(column_drift)
        if rows and profile["null_rate"] > null_threshold:
            anomalies["high_null_columns"].append(
                {
                    "column": name,
                    "position": profile["position"],
                    "null_count": profile["null_count"],
                    "null_rate": profile["null_rate"],
                }
            )
    anomalies["type_drift"] = sorted(drift, key=lambda item: (item["line"], item["position"]))
    return report
