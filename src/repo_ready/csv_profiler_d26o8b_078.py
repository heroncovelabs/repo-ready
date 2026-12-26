"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

Pure standard library (``csv``, ``datetime``, ``io``).  :func:`profile_csv`
takes CSV text and returns a JSON-serializable report:

- ``dialect``: delimiter, quotechar and line terminator detected by
  :func:`sniff_dialect` (falls back to ``,`` / ``"`` when sniffing fails);
- ``row_count``: number of data rows (ragged rows included);
- ``columns``: one entry per header column, in header order, with
  ``name``, ``type`` (``int``, ``float``, ``bool``, ``iso_date``, ``string``
  or ``empty`` when a column has no non-null values), ``null_count``,
  ``null_rate``, ``distinct_count`` and ``min``/``max`` bounds;
- ``anomalies``: a list of dicts with ``kind``, ``line`` (1-based physical
  line number in the input text) and ``detail``.

Anomaly kinds:

- ``duplicate_header``: a header name that already appeared earlier;
- ``ragged_row``: a data row whose field count differs from the header;
- ``type_drift``: a non-null value that does not match the column's
  inferred type;
- ``high_null_rate``: a column whose null rate is at least
  ``HIGH_NULL_RATE`` (reported with ``line`` set to the header line).

Type inference per column uses the non-null values.  Each value is classified
(int, float, bool true/false/yes/no, iso_date, or string).  Numeric values
(int and float together) form one group.  The column type is the most common
group; ties go to numeric, then bool, iso_date, string.  A numeric column
with any float value is ``float``.  Non-null values that do not fit the
chosen type are reported as ``type_drift``.  A string column never drifts.
Output is fully deterministic: columns keep header order and anomalies are
sorted by (line, kind, detail).
"""

from __future__ import annotations

import csv
import io
from datetime import date
from typing import Any

__all__ = [
    "HIGH_NULL_RATE",
    "ANOMALY_KINDS",
    "COLUMN_TYPES",
    "sniff_dialect",
    "profile_csv",
]

#: Null rate at or above which a column is flagged ``high_null_rate``.
HIGH_NULL_RATE = 0.5

ANOMALY_KINDS = ("duplicate_header", "ragged_row", "type_drift", "high_null_rate")

COLUMN_TYPES = ("int", "float", "bool", "iso_date", "string", "empty")

_NULL_TOKENS = frozenset({"", "null", "none", "na", "n/a", "nan"})
_BOOL_TOKENS = frozenset({"true", "false", "yes", "no"})
_DEFAULT_DELIMITER = ","
_DEFAULT_QUOTECHAR = '"'
_SNIFF_DELIMITERS = ",;\t|"


def _is_null(value: str) -> bool:
    return value.strip().lower() in _NULL_TOKENS


def _classify(value: str) -> str:
    """Return the narrowest type name that accepts a non-null ``value``."""
    text = value.strip()
    try:
        int(text)
        return "int"
    except ValueError:
        pass
    try:
        float(text)
        return "float"
    except ValueError:
        pass
    if text.lower() in _BOOL_TOKENS:
        return "bool"
    if _is_iso_date(text):
        return "iso_date"
    return "string"


def _is_iso_date(text: str) -> bool:
    if len(text) != 10 or text[4] != "-" or text[7] != "-":
        return False
    try:
        date.fromisoformat(text)
    except ValueError:
        return False
    return True


def _fits(kind: str, value: str) -> bool:
    """Return True when a non-null ``value`` is compatible with ``kind``."""
    if kind == "string":
        return True
    found = _classify(value)
    if kind == "float":
        return found in ("int", "float")
    return found == kind


def _infer_type(values: list[str]) -> str:
    """Return the dominant column type of the non-null ``values``.

    Numeric values are counted together; the column is ``float`` when any
    of them is a float, otherwise ``int``.  Ties are broken in the order
    numeric, bool, iso_date, string.
    """
    if not values:
        return "empty"
    counts = {"int": 0, "float": 0, "bool": 0, "iso_date": 0, "string": 0}
    for v in values:
        counts[_classify(v)] += 1
    numeric = counts["int"] + counts["float"]
    groups = [
        (numeric, "float" if counts["float"] else "int"),
        (counts["bool"], "bool"),
        (counts["iso_date"], "iso_date"),
        (counts["string"], "string"),
    ]
    best = max(groups, key=lambda g: g[0])
    return best[1]


def sniff_dialect(text: str) -> dict[str, str]:
    """Return ``{"delimiter", "quotechar", "lineterminator"}`` for ``text``.

    Uses :class:`csv.Sniffer` restricted to common delimiters; when sniffing
    fails (single column, empty text, ambiguous data) the comma/double-quote
    defaults are returned.  Line terminator is ``\\r\\n`` when the text
    contains it, otherwise ``\\n``.
    """
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    lineterminator = "\r\n" if "\r\n" in text else "\n"
    delimiter = _DEFAULT_DELIMITER
    quotechar = _DEFAULT_QUOTECHAR
    sample = text[:65536]
    if sample.strip():
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=_SNIFF_DELIMITERS)
            delimiter = dialect.delimiter
            quotechar = dialect.quotechar or _DEFAULT_QUOTECHAR
        except csv.Error:
            pass
    return {
        "delimiter": delimiter,
        "quotechar": quotechar,
        "lineterminator": lineterminator,
    }

def _rows_with_lines(text: str, dialect: dict[str, str]) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for each non-blank CSV record.

    ``start_line`` is the 1-based physical line on which the record starts;
    quoted fields spanning several lines are therefore reported at their
    first line.  Blank lines are skipped.
    """
    reader = csv.reader(
        io.StringIO(text, newline=""),
        delimiter=dialect["delimiter"],
        quotechar=dialect["quotechar"],
    )
    records: list[tuple[int, list[str]]] = []
    previous = 0
    for fields in reader:
        start = previous + 1
        previous = reader.line_num
        if not fields or all(not f.strip() for f in fields):
            continue
        records.append((start, fields))
    return records


def _bounds(kind: str, values: list[str]) -> tuple[Any, Any]:
    """Return ``(min, max)`` for the non-null ``values`` of a column type."""
    if not values or kind in ("bool", "empty"):
        return None, None
    if kind == "int":
        numbers = [int(v) for v in values]
        return min(numbers), max(numbers)
    if kind == "float":
        numbers = [float(v) for v in values]
        return min(numbers), max(numbers)
    return min(values), max(values)


def profile_csv(text: str) -> dict[str, Any]:
    """Profile CSV ``text`` and return a JSON-serializable report.

    The first non-blank record is the header.  Raises :class:`ValueError`
    when ``text`` is not a string or holds no non-blank record.
    """
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    if not text.strip():
        raise ValueError("CSV text is empty")
    dialect = sniff_dialect(text)
    records = _rows_with_lines(text, dialect)
    if not records:
        raise ValueError("CSV text has no non-blank records")

    header_line, header = records[0]
    names = [h.strip() for h in header]
    anomalies: list[dict[str, Any]] = []

    seen: dict[str, int] = {}
    for index, name in enumerate(names, start=1):
        if name in seen:
            anomalies.append(
                {
                    "kind": "duplicate_header",
                    "line": header_line,
                    "detail": f"column {index} repeats header {name!r} "
                    f"from column {seen[name]}",
                }
            )
        else:
            seen[name] = index

    data = records[1:]
    width = len(names)
    columns_values: list[list[str]] = [[] for _ in names]
    null_counts = [0] * width
    for line, fields in data:
        if len(fields) != width:
            anomalies.append(
                {
                    "kind": "ragged_row",
                    "line": line,
                    "detail": f"expected {width} fields, got {len(fields)}",
                }
            )
        for col in range(width):
            raw = fields[col] if col < len(fields) else ""
            if _is_null(raw):
                null_counts[col] += 1
            else:
                columns_values[col].append(raw.strip())

    row_count = len(data)
    columns: list[dict[str, Any]] = []
    for col, name in enumerate(names):
        values = columns_values[col]
        kind = _infer_type(values)
        for line, fields in data:
            raw = fields[col] if col < len(fields) else ""
            if not _is_null(raw) and not _fits(kind, raw):
                anomalies.append(
                    {
                        "kind": "type_drift",
                        "line": line,
                        "detail": f"column {name!r} expected {kind}, got {raw.strip()!r}",
                    }
                )
        low, high = _bounds(kind, [v for v in values if _fits(kind, v)])
        null_rate = round(null_counts[col] / row_count, 4) if row_count else 0.0
        if row_count and null_rate >= HIGH_NULL_RATE:
            anomalies.append(
                {
                    "kind": "high_null_rate",
                    "line": header_line,
                    "detail": f"column {name!r} null rate {null_rate}",
                }
            )
        columns.append(
            {
                "name": name,
                "type": kind,
                "null_count": null_counts[col],
                "null_rate": null_rate,
                "distinct_count": len(set(values)),
                "min": low,
                "max": high,
            }
        )

    anomalies.sort(key=lambda a: (a["line"], a["kind"], a["detail"]))
    return {
        "dialect": dialect,
        "row_count": row_count,
        "column_count": width,
        "columns": columns,
        "anomalies": anomalies,
    }
