"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` reads CSV text with the standard :mod:`csv` module only.
The first non-blank record is the header; every later non-blank record is a
data row.  Blank lines are skipped but still count towards line numbers.

Dialect
-------
Unless ``delimiter`` is given, the delimiter is the candidate from
``CANDIDATE_DELIMITERS`` that splits the header into the most fields; ties
go to the earlier candidate, so ``,`` wins when nothing else splits better.

Column profile
--------------
Values are stripped of surrounding whitespace.  A value is null when it is
empty or matches one of ``null_tokens`` (case-insensitive).  Each non-null
value is classified as ``bool`` (``true``/``false``), ``int``, ``float``
(finite decimal or exponent notation), ``iso_date`` (a valid ``YYYY-MM-DD``)
or ``string``.  A column's ``type`` is the single kind shared by all of its
non-null values; ``int`` mixed with ``float`` widens to ``float`` and any
other mix, or a column with no non-null values, is ``string``.  ``min`` and
``max`` are typed for numeric and bool columns, ISO strings for dates and
lexicographic for strings (``None`` when the column has no values).

Anomalies
---------
``ragged_row``
    A data row whose field count differs from the header.  Missing fields
    count as nulls; extra fields are ignored for profiling.
``duplicate_header``
    A header name (after stripping) used by more than one column.
``high_null``
    A column whose null rate is strictly greater than ``high_null_threshold``.
``type_drift``
    A value whose kind differs from the column's dominant kind, i.e. the most
    common kind (``int`` counts as ``float`` when both occur; ties go to the
    earlier kind in ``TYPES``).

Every anomaly carries the exact 1-based physical ``line`` where its record
starts; column-level anomalies use the header line.  Anomalies are sorted by
line, then column index, then kind.  Reports contain only JSON-serializable
values and are fully deterministic.
"""

import csv
import io
import math
import re
from datetime import date

__all__ = ["CANDIDATE_DELIMITERS", "DEFAULT_NULL_TOKENS", "TYPES", "profile_csv"]

TYPES = ("bool", "int", "float", "iso_date", "string")
CANDIDATE_DELIMITERS = (",", ";", "\t", "|")
DEFAULT_NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})

_INT_RE = re.compile(r"[+-]?[0-9]+")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+\.[0-9]*|\.[0-9]+|[0-9]+)(?:[eE][+-]?[0-9]+)?")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


def _classify(value: str) -> str:
    """Return the kind of a stripped, non-null value."""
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


def _convert(value: str, column_type: str) -> object:
    """Convert a value to the comparable form used for ``min``/``max``."""
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return value.lower() == "true"
    return value


def _infer_type(kinds: set[str]) -> str:
    if len(kinds) == 1:
        return next(iter(kinds))
    if kinds == {"int", "float"}:
        return "float"
    return "string"


def _dominant_kind(counts: dict[str, int]) -> str:
    folded = dict(counts)
    if "int" in folded and "float" in folded:
        folded["float"] += folded.pop("int")
    return max(folded, key=lambda kind: (folded[kind], -TYPES.index(kind)))


def _fold(kind: str, dominant: str) -> str:
    return "float" if kind == "int" and dominant == "float" else kind


def _detect_delimiter(text: str) -> str:
    first_line = next((line for line in text.splitlines() if line.strip()), "")
    widths = [
        len(next(csv.reader([first_line], delimiter=candidate), []))
        for candidate in CANDIDATE_DELIMITERS
    ]
    return CANDIDATE_DELIMITERS[widths.index(max(widths))]


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    start = 1
    for fields in reader:
        if fields:
            records.append((start, fields))
        start = reader.line_num + 1
    return records


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    null_tokens: frozenset[str] = DEFAULT_NULL_TOKENS,
    high_null_threshold: float = 0.5,
) -> dict:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report."""
    if delimiter is None:
        delimiter = _detect_delimiter(text)
    lowered_nulls = {token.lower() for token in null_tokens}
    records = _read_records(text, delimiter)
    report: dict = {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "anomalies": [],
    }
    if not records:
        return report

    header_line, header = records[0]
    rows = records[1:]
    names = [name.strip() for name in header]
    anomalies: list[dict] = []

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(names):
        positions.setdefault(name, []).append(index)
    for name, indexes in positions.items():
        if len(indexes) > 1:
            anomalies.append(
                {
                    "kind": "duplicate_header",
                    "line": header_line,
                    "column": name,
                    "index": indexes[0],
                    "indexes": indexes,
                }
            )

    for line, fields in rows:
        if len(fields) != len(names):
            anomalies.append(
                {
                    "kind": "ragged_row",
                    "line": line,
                    "expected": len(names),
                    "found": len(fields),
                }
            )

    columns = []
    for index, name in enumerate(names):
        null_count = 0
        observed: list[tuple[int, str, str]] = []
        for line, fields in rows:
            value = fields[index].strip() if index < len(fields) else ""
            if value.lower() in lowered_nulls:
                null_count += 1
            else:
                observed.append((line, value, _classify(value)))

        counts: dict[str, int] = {}
        for _, _, kind in observed:
            counts[kind] = counts.get(kind, 0) + 1
        column_type = _infer_type(set(counts))
        converted = [_convert(value, column_type) for _, value, _ in observed]
        null_rate = round(null_count / len(rows), 6) if rows else 0.0

        columns.append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "type_counts": {kind: counts[kind] for kind in TYPES if kind in counts},
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({value for _, value, _ in observed}),
                "min": min(converted) if converted else None,
                "max": max(converted) if converted else None,
            }
        )

        if null_rate > high_null_threshold:
            anomalies.append(
                {
                    "kind": "high_null",
                    "line": header_line,
                    "column": name,
                    "index": index,
                    "null_rate": null_rate,
                }
            )
        if len(counts) > 1:
            dominant = _dominant_kind(counts)
            for line, value, kind in observed:
                if _fold(kind, dominant) != dominant:
                    anomalies.append(
                        {
                            "kind": "type_drift",
                            "line": line,
                            "column": name,
                            "index": index,
                            "value": value,
                            "expected": dominant,
                            "found": kind,
                        }
                    )

    anomalies.sort(key=lambda item: (item["line"], item.get("index", -1), item["kind"]))
    report["header_line"] = header_line
    report["row_count"] = len(rows)
    report["columns"] = columns
    report["anomalies"] = anomalies
    return report
