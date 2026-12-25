"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard :mod:`csv` module.  The
first non-blank record is the header; every later non-blank record is a data
row.  Blank lines are skipped but still count towards line numbers, and a
record whose quoted field spans several physical lines is reported at the
line where it starts.  All line numbers are 1-based.

Dialect
-------
When no delimiter is given, the candidate (``,``, ``;``, tab, ``|``) that
occurs most often in the first non-blank line is used; ties go to the earlier
candidate and a line with none of them falls back to ``,``.

Value kinds
-----------
Each cell is stripped and classified as the first match of:

``null``
    Empty, or ``null``, ``none``, ``na`` or ``n/a`` (case-insensitive).
    Cells missing from a short row are also null.
``bool``
    ``true`` or ``false`` (case-insensitive).
``int``
    Optional sign followed by digits.
``float``
    A finite decimal number, optionally with an exponent.
``iso_date``
    A valid calendar date written ``YYYY-MM-DD``.
``string``
    Anything else.

Column type
-----------
A column takes the most frequent non-null kind, where ``int`` values count as
``float`` if the column holds any float.  Ties go to the more general kind
(``string`` > ``iso_date`` > ``bool`` > ``float`` > ``int``).  A column with
no non-null values is ``string``.  ``min`` and ``max`` cover the values that
conform to the column type (numbers, booleans, ISO date strings or strings),
and are ``None`` when there are none.  ``distinct_count`` counts distinct
non-null stripped values; ``null_rate`` is rounded to six decimals.

Anomalies
---------
``duplicate_header``
    A header name (compared after stripping) used by more than one column;
    reported once per name at the header line.
``ragged_row``
    A data row whose field count differs from the header's.
``type_drift``
    A non-null cell whose kind does not conform to its column type.  An
    ``int`` conforms to a ``float`` column and anything conforms to a
    ``string`` column.
``high_null``
    A column whose null rate is strictly above ``null_threshold``.  It has
    no single line, so ``line`` is ``None``.

Every anomaly is a dict with ``kind``, ``line``, ``column`` (the 1-based
column position, or ``None``) and ``message``.  Anomalies are sorted by line
(``None`` last), then column position, then kind.  The report contains only
JSON-serializable values and is fully deterministic.
"""

import csv
import io
import math
import re
from collections import Counter
from datetime import date

__all__ = ["profile_csv"]

DELIMITER_CANDIDATES = (",", ";", "\t", "|")
NULL_TOKENS = frozenset({"", "null", "none", "na", "n/a"})
TYPE_GENERALITY = ("int", "float", "bool", "iso_date", "string")

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _sniff_delimiter(text: str) -> str:
    first_line = next((line for line in text.splitlines() if line.strip()), "")
    best = max(DELIMITER_CANDIDATES, key=lambda c: (first_line.count(c), -DELIMITER_CANDIDATES.index(c)))
    return best if first_line.count(best) else ","


def _classify(value: str) -> str:
    if value.lower() in NULL_TOKENS:
        return "null"
    if value.lower() in ("true", "false"):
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


def _conforms(kind: str, column_type: str) -> bool:
    return kind == column_type or column_type == "string" or (kind, column_type) == ("int", "float")


def _bound_value(value: str, column_type: str) -> object:
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return value.lower() == "true"
    return value


def _records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank CSV record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    previous_line = 0
    for fields in reader:
        start_line = previous_line + 1
        previous_line = reader.line_num
        if not fields or (len(fields) == 1 and not fields[0].strip()):
            continue
        records.append((start_line, fields))
    return records


def _anomaly(kind: str, line: int | None, column: int | None, message: str) -> dict:
    return {"kind": kind, "line": line, "column": column, "message": message}


def _profile_column(
    position: int, name: str, cells: list[tuple[int, str]], row_count: int
) -> tuple[dict, list[dict]]:
    kinds = [(line, value, _classify(value)) for line, value in cells]
    counts = Counter(kind for _, _, kind in kinds if kind != "null")
    if "float" in counts and "int" in counts:
        counts["float"] += counts.pop("int")
    if counts:
        column_type = max(counts, key=lambda k: (counts[k], TYPE_GENERALITY.index(k)))
    else:
        column_type = "string"

    null_count = sum(1 for _, _, kind in kinds if kind == "null") + row_count - len(cells)
    bounds = []
    drift = []
    for line, value, kind in kinds:
        if kind == "null":
            continue
        if _conforms(kind, column_type):
            bounds.append(_bound_value(value, column_type))
        else:
            drift.append(
                _anomaly(
                    "type_drift",
                    line,
                    position,
                    f"column {name!r}: value {value!r} is {kind}, expected {column_type}",
                )
            )
    profile = {
        "position": position,
        "name": name,
        "type": column_type,
        "null_count": null_count,
        "null_rate": round(null_count / row_count, 6) if row_count else 0.0,
        "distinct_count": len({value for _, value, kind in kinds if kind != "null"}),
        "min": min(bounds) if bounds else None,
        "max": max(bounds) if bounds else None,
    }
    return profile, drift


def profile_csv(text: str, *, delimiter: str | None = None, null_threshold: float = 0.5) -> dict:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report."""
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    report: dict = {
        "dialect": {"delimiter": delimiter},
        "header": [],
        "row_count": 0,
        "columns": [],
        "anomalies": [],
    }
    records = _records(text, delimiter)
    if not records:
        return report

    (header_line, raw_header), rows = records[0], records[1:]
    header = [name.strip() for name in raw_header]
    anomalies = []

    positions_by_name: dict[str, list[int]] = {}
    for position, name in enumerate(header, start=1):
        positions_by_name.setdefault(name, []).append(position)
    for name, positions in positions_by_name.items():
        if len(positions) > 1:
            anomalies.append(
                _anomaly(
                    "duplicate_header",
                    header_line,
                    positions[0],
                    f"header {name!r} appears at columns {positions}",
                )
            )

    for line, fields in rows:
        if len(fields) != len(header):
            anomalies.append(
                _anomaly("ragged_row", line, None, f"expected {len(header)} fields, found {len(fields)}")
            )

    columns = []
    for position, name in enumerate(header, start=1):
        cells = [(line, fields[position - 1].strip()) for line, fields in rows if position <= len(fields)]
        profile, drift = _profile_column(position, name, cells, len(rows))
        columns.append(profile)
        anomalies.extend(drift)
        if profile["null_rate"] > null_threshold:
            anomalies.append(
                _anomaly(
                    "high_null",
                    None,
                    position,
                    f"column {name!r} null rate {profile['null_rate']} exceeds {null_threshold}",
                )
            )

    anomalies.sort(
        key=lambda a: (
            a["line"] is None,
            a["line"] or 0,
            a["column"] or 0,
            a["kind"],
        )
    )
    report.update(header=header, row_count=len(rows), columns=columns, anomalies=anomalies)
    return report
