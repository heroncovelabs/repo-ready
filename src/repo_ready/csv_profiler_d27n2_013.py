"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

Pure standard library (uses only :mod:`csv`).  :func:`profile_csv` takes CSV
text and returns a JSON-serialisable mapping with:

- ``dialect``: the delimiter, quote character and line terminator inferred by
  :class:`csv.Sniffer` (falling back to comma / double quote);
- ``columns``: one entry per header column, in header order, each with the
  inferred ``type`` (``int``, ``float``, ``bool``, ``iso_date`` or ``string``),
  ``null_count``, ``null_rate``, ``distinct_count``, and ``min``/``max`` bounds
  (numeric bounds for numeric columns, ISO date strings for date columns,
  lexicographic bounds for string columns, ``None`` when no value exists);
- ``anomalies``: a list of findings sorted by ``(line, kind, column)``, where
  each finding has ``kind``, ``line`` (1-based physical line number of the
  CSV record), ``column`` (header name or ``None``) and ``detail``.

Anomaly kinds:

- ``duplicate_header``: a header name repeated; reported once per repeat.
- ``ragged_row``: a data row whose field count differs from the header.
- ``high_null_column``: a column whose null rate exceeds ``high_null_threshold``
  (reported at the header line, line 1 of the header record).
- ``type_drift``: a value whose type does not match the column's inferred type
  (the column type is the most specific type that fits all non-null values
  with a fallback to ``string``).

Null values are empty fields or fields that are whitespace only.
"""

from __future__ import annotations

import csv
import io
import re
from collections.abc import Iterable
from datetime import date

__all__ = [
    "COLUMN_TYPES",
    "ANOMALY_KINDS",
    "DEFAULT_HIGH_NULL_THRESHOLD",
    "profile_csv",
]

#: Column types from most to least specific.
COLUMN_TYPES = ("int", "float", "bool", "iso_date", "string")

ANOMALY_KINDS = (
    "duplicate_header",
    "ragged_row",
    "high_null_column",
    "type_drift",
)

DEFAULT_HIGH_NULL_THRESHOLD = 0.5

_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")
_DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
_BOOL_VALUES = frozenset({"true", "false"})


def _is_null(value: str) -> bool:
    return value.strip() == ""


def _parse_iso_date(value: str) -> str | None:
    match = _DATE_RE.match(value)
    if not match:
        return None
    try:
        date(int(match.group(1)), int(match.group(2)), int(match.group(3)))
    except ValueError:
        return None
    return value


def _classify(value: str) -> str:
    """Return the most specific type name for a single non-null value."""
    text = value.strip()
    if _INT_RE.match(text):
        return "int"
    if _FLOAT_RE.match(text):
        return "float"
    if text.lower() in _BOOL_VALUES:
        return "bool"
    if _parse_iso_date(text) is not None:
        return "iso_date"
    return "string"


def _column_type(kinds: list[str]) -> str:
    """Pick the column type from the per-value kinds.

    The column type is the most common kind when it covers at least half of
    the non-null values; otherwise the column is ``string``.  Integers in a
    column of floats count as floats, so ``int`` plus ``float`` is ``float``.
    """
    if not kinds:
        return "string"
    counts: dict[str, int] = {}
    for kind in kinds:
        counts[kind] = counts.get(kind, 0) + 1
    if set(counts) <= {"int", "float"} and "float" in counts:
        return "float"
    if set(counts) == {"int"}:
        return "int"
    top = max(counts.values())
    winners = [k for k, v in counts.items() if v == top]
    if len(winners) == 1 and top * 2 >= len(kinds):
        return winners[0]
    return "string"


def _sniff_dialect(text: str) -> dict[str, str]:
    try:
        dialect = csv.Sniffer().sniff(text, delimiters=",;\t|")
        delimiter = dialect.delimiter
        quotechar = dialect.quotechar
    except csv.Error:
        delimiter = ","
        quotechar = '"'
    return {
        "delimiter": delimiter,
        "quotechar": quotechar,
        "lineterminator": "\n",
    }


def _validate_threshold(threshold: float) -> float:
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise TypeError("high_null_threshold must be a number")
    if not 0.0 <= float(threshold) <= 1.0:
        raise ValueError("high_null_threshold must be between 0 and 1")
    return float(threshold)


def _bounds(values: list[str], column_type: str) -> tuple[object, object]:
    if not values:
        return None, None
    if column_type == "int":
        nums = [int(v.strip()) for v in values]
        return min(nums), max(nums)
    if column_type == "float":
        nums = [float(v.strip()) for v in values]
        return min(nums), max(nums)
    if column_type == "iso_date":
        texts = [v.strip() for v in values]
        return min(texts), max(texts)
    if column_type == "bool":
        texts = sorted({v.strip().lower() for v in values})
        return texts[0], texts[-1]
    texts = [v for v in values]
    return min(texts), max(texts)


def profile_csv(
    text: str,
    *,
    high_null_threshold: float = DEFAULT_HIGH_NULL_THRESHOLD,
) -> dict:
    """Profile CSV ``text`` and return a deterministic, JSON-serialisable report.

    Raises :class:`TypeError` if ``text`` is not a string or the threshold is
    not a number, and :class:`ValueError` if the threshold lies outside
    ``[0, 1]``.  Empty text yields a report with no columns and no anomalies.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    threshold = _validate_threshold(high_null_threshold)

    dialect = _sniff_dialect(text) if text.strip() else {
        "delimiter": ",",
        "quotechar": '"',
        "lineterminator": "\n",
    }

    reader = csv.reader(
        io.StringIO(text),
        delimiter=dialect["delimiter"],
        quotechar=dialect["quotechar"],
    )
    records: list[tuple[int, list[str]]] = []
    for row in reader:
        records.append((reader.line_num, row))

    # Skip wholly blank records, they carry no data.
    records = [(ln, row) for ln, row in records if row]

    if not records:
        return {
            "dialect": dialect,
            "row_count": 0,
            "column_count": 0,
            "columns": [],
            "anomalies": [],
        }

    header_line, header = records[0]
    data = records[1:]
    anomalies: list[dict] = []

    seen: dict[str, int] = {}
    names: list[str] = []
    for name in header:
        if name in seen:
            anomalies.append(
                {
                    "kind": "duplicate_header",
                    "line": header_line,
                    "column": name,
                    "detail": f"header name {name!r} repeats column {seen[name] + 1}",
                }
            )
        else:
            seen[name] = len(names)
        names.append(name)
    column_count = len(header)

    columns_out: list[dict] = []
    for index, name in enumerate(names):
        values: list[tuple[int, str]] = []
        null_count = 0
        for line, row in data:
            if len(row) != column_count:
                continue
            value = row[index]
            if _is_null(value):
                null_count += 1
            else:
                values.append((line, value))

        row_total = len(data)
        null_rate = round(null_count / row_total, 6) if row_total else 0.0
        kinds = [_classify(v) for _, v in values]
        column_type = _column_type(kinds)
        fitting = [
            v
            for _, v in values
            if column_type == "string"
            or _classify(v) == column_type
            or (column_type == "float" and _classify(v) == "int")
        ]
        plain = [v for _, v in values]
        low, high = _bounds(fitting, column_type) if fitting else (None, None)

        for line, value in values:
            kind = _classify(value)
            if column_type == "float" and kind == "int":
                continue
            if kind != column_type:
                anomalies.append(
                    {
                        "kind": "type_drift",
                        "line": line,
                        "column": name,
                        "detail": (
                            f"value {value.strip()!r} is {kind}, "
                            f"column is {column_type}"
                        ),
                    }
                )

        if row_total and null_rate > threshold:
            anomalies.append(
                {
                    "kind": "high_null_column",
                    "line": header_line,
                    "column": name,
                    "detail": f"null rate {null_rate} exceeds {threshold}",
                }
            )

        columns_out.append(
            {
                "name": name,
                "type": column_type,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({v.strip() for v in plain}),
                "min": low,
                "max": high,
            }
        )

    for line, row in data:
        if len(row) != column_count:
            anomalies.append(
                {
                    "kind": "ragged_row",
                    "line": line,
                    "column": None,
                    "detail": (
                        f"row has {len(row)} fields, header has {column_count}"
                    ),
                }
            )

    anomalies.sort(key=lambda a: (a["line"], a["kind"], a["column"] or ""))

    return {
        "dialect": dialect,
        "row_count": len(data),
        "column_count": column_count,
        "columns": columns_out,
        "anomalies": anomalies,
    }
