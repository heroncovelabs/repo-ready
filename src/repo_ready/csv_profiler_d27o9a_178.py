"""Deterministic CSV dialect/schema profiler and data-quality anomaly detector.

Pure standard library (:mod:`csv`).  :func:`profile_csv` takes CSV text and
returns a JSON-serializable report dictionary with:

- ``dialect``: the detected delimiter, quote character and line terminator
  style (``"\\n"``, ``"\\r\\n"`` or ``"\\r"``);
- ``columns``: one entry per header column, in header order, with the
  inferred ``type`` (``int``, ``float``, ``bool``, ``iso_date``, ``string``
  or ``empty`` when a column has no non-null values), ``null_count``,
  ``null_rate``, ``distinct_count`` and ``min``/``max`` bounds over the
  non-null values (``None`` when there are none);
- ``anomalies``: a list of dictionaries, sorted by line then kind, each with
  ``kind``, ``line`` (1-based physical line number of the row where the
  problem was found) and ``detail``.

Anomaly kinds:

- ``duplicate_header``: a header name repeats; ``line`` is the header line.
- ``ragged_row``: a data row has a different number of fields than the header.
- ``type_drift``: a value does not match the type inferred for its column
  (the type is the majority type of the non-null values, ties resolved in
  the order int, float, bool, iso_date, string).
- ``high_null_column``: a column whose null rate is at least
  ``HIGH_NULL_RATE`` (line is the header line).

A cell is null when it is empty or whitespace-only.  Line numbers count
physical lines from 1, so the header is line 1 and the first data row is
line 2 unless a quoted field spans lines (the line where the row starts is
reported).

Inputs are validated: ``text`` must be a string, ``high_null_rate`` must be
a number in ``[0, 1]``.  Empty text raises :class:`ValueError`.
"""

from __future__ import annotations

import csv
import io
import re
from collections import Counter
from datetime import date

__all__ = [
    "ANOMALY_KINDS",
    "COLUMN_TYPES",
    "HIGH_NULL_RATE",
    "profile_csv",
]

HIGH_NULL_RATE = 0.5

#: Anomaly kinds in the order they are reported for ties on a line.
ANOMALY_KINDS = ("duplicate_header", "ragged_row", "type_drift", "high_null_column")

#: Inferred column types, most specific first.
COLUMN_TYPES = ("int", "float", "bool", "iso_date", "string")

_TYPE_PRIORITY = {name: index for index, name in enumerate(COLUMN_TYPES)}
_BOOL_VALUES = frozenset({"true", "false", "yes", "no"})
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _is_int(value: str) -> bool:
    try:
        int(value)
    except ValueError:
        return False
    return True


def _is_float(value: str) -> bool:
    try:
        float(value)
    except ValueError:
        return False
    return True


def _is_bool(value: str) -> bool:
    return value.lower() in _BOOL_VALUES


def _is_iso_date(value: str) -> bool:
    if not _ISO_DATE_RE.match(value):
        return False
    try:
        date.fromisoformat(value)
    except ValueError:
        return False
    return True


def _value_type(value: str) -> str:
    """Return the most specific type name of a non-null, stripped value."""
    if _is_int(value):
        return "int"
    if _is_float(value):
        return "float"
    if _is_bool(value):
        return "bool"
    if _is_iso_date(value):
        return "iso_date"
    return "string"


def _is_compatible(value: str, column_type: str) -> bool:
    """Return True when a stripped non-null value fits ``column_type``."""
    if column_type == "string":
        return True
    if column_type == "int":
        return _is_int(value)
    if column_type == "float":
        return _is_float(value)
    if column_type == "bool":
        return _is_bool(value)
    if column_type == "iso_date":
        return _is_iso_date(value)
    return False


def _sort_key(value: str, column_type: str) -> object:
    """Sort key for min/max bounds, comparing numerically where possible."""
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return value.lower() in ("true", "yes")
    return value


def _detect_dialect(text: str) -> dict[str, str]:
    """Sniff the delimiter/quote character, falling back to comma and quote."""
    if "\r\n" in text:
        terminator = "\r\n"
    elif "\r" in text:
        terminator = "\r"
    else:
        terminator = "\n"
    try:
        sniffed = csv.Sniffer().sniff(text[:4096], delimiters=",;\t|")
        delimiter, quotechar = sniffed.delimiter, sniffed.quotechar
    except csv.Error:
        delimiter, quotechar = ",", '"'
    return {"delimiter": delimiter, "quotechar": quotechar, "line_terminator": terminator}


def _validate_rate(high_null_rate: object) -> float:
    if isinstance(high_null_rate, bool) or not isinstance(high_null_rate, (int, float)):
        raise TypeError(f"high_null_rate must be a number, got {high_null_rate!r}")
    if not 0 <= high_null_rate <= 1:
        raise ValueError(f"high_null_rate must be between 0 and 1, got {high_null_rate!r}")
    return float(high_null_rate)


def _read_rows(text: str, dialect: dict[str, str]) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank CSV record."""
    reader = csv.reader(
        io.StringIO(text, newline=""),
        delimiter=dialect["delimiter"],
        quotechar=dialect["quotechar"],
    )
    records: list[tuple[int, list[str]]] = []
    start = 1
    for fields in reader:
        end = reader.line_num
        if fields:  # csv yields [] for blank lines; they are skipped
            records.append((start, fields))
        start = end + 1
    return records


def _typed_value(value: str, column_type: str) -> object:
    """Convert a compatible stripped value to its JSON-friendly Python value."""
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return value.lower() in ("true", "yes")
    return value


def _profile_column(name: str, values: list[str]) -> tuple[dict[str, object], list[str]]:
    """Profile one column; return its report and the drifted values' details.

    ``values`` are the stripped cells of the column (null cells included as "").
    Returns ``(report, drift_indexes)`` where ``drift_indexes`` lists the
    positions in ``values`` whose value does not fit the inferred type.
    """
    total = len(values)
    non_null = [(i, v) for i, v in enumerate(values) if v != ""]
    null_count = total - len(non_null)
    if non_null:
        counts = Counter(_value_type(v) for _, v in non_null)
        column_type = min(counts, key=lambda t: (-counts[t], _TYPE_PRIORITY[t]))
    else:
        column_type = "empty"
    compatible = [v for _, v in non_null if column_type == "empty" or _is_compatible(v, column_type)]
    drift = [i for i, v in non_null if column_type != "empty" and not _is_compatible(v, column_type)]
    if compatible and column_type != "empty":
        low = min(compatible, key=lambda v: _sort_key(v, column_type))
        high = max(compatible, key=lambda v: _sort_key(v, column_type))
        min_value: object = _typed_value(low, column_type)
        max_value: object = _typed_value(high, column_type)
    else:
        min_value = None
        max_value = None
    report = {
        "name": name,
        "type": column_type,
        "null_count": null_count,
        "null_rate": round(null_count / total, 4) if total else 0.0,
        "distinct_count": len({v for _, v in non_null}),
        "min": min_value,
        "max": max_value,
    }
    return report, drift


def _empty_report(dialect: dict[str, str]) -> dict[str, object]:
    return {"dialect": dialect, "row_count": 0, "columns": [], "anomalies": []}


def profile_csv(text: str, *, high_null_rate: float = HIGH_NULL_RATE) -> dict[str, object]:
    """Profile CSV ``text`` and return a deterministic JSON-serializable report.

    The first non-blank record is the header.  Ragged rows are reported and
    excluded from column statistics; ``row_count`` counts the data rows that
    were profiled (not ragged).  Columns with at least one data row and a
    null rate of at least ``high_null_rate`` are flagged.

    Raises :class:`TypeError` for a non-string ``text`` or a non-numeric
    ``high_null_rate``, and :class:`ValueError` for empty/whitespace-only
    text or a ``high_null_rate`` outside ``[0, 1]``.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}")
    threshold = _validate_rate(high_null_rate)
    if not text.strip():
        raise ValueError("CSV text is empty")
    dialect = _detect_dialect(text)
    records = _read_rows(text, dialect)
    if not records:
        raise ValueError("CSV text has no header row")
    header_line, header_fields = records[0]
    names = [field.strip() for field in header_fields]
    width = len(names)

    anomalies: list[dict[str, object]] = []
    seen: dict[str, int] = {}
    for name in names:
        seen[name] = seen.get(name, 0) + 1
        if seen[name] >= 2:  # every repeat of a name is reported
            anomalies.append({
                "kind": "duplicate_header",
                "line": header_line,
                "detail": f"header name {name!r} is repeated",
            })

    data: list[tuple[int, list[str]]] = []
    for line, fields in records[1:]:
        if len(fields) != width:
            anomalies.append({
                "kind": "ragged_row",
                "line": line,
                "detail": f"expected {width} fields, got {len(fields)}",
            })
        else:
            data.append((line, [field.strip() for field in fields]))

    columns: list[dict[str, object]] = []
    for index, name in enumerate(names):
        values = [row[index] for _, row in data]
        report, drift = _profile_column(name, values)
        report["index"] = index
        columns.append(report)
        for position in drift:
            line = data[position][0]
            anomalies.append({
                "kind": "type_drift",
                "line": line,
                "detail": f"column {name!r} value {values[position]!r} is not {report['type']}",
            })
        if data and report["null_rate"] >= threshold:
            anomalies.append({
                "kind": "high_null_column",
                "line": header_line,
                "detail": f"column {name!r} null rate {report['null_rate']} >= {threshold}",
            })

    anomalies.sort(key=lambda a: (a["line"], ANOMALY_KINDS.index(a["kind"]), a["detail"]))
    return {
        "dialect": dialect,
        "row_count": len(data),
        "columns": columns,
        "anomalies": anomalies,
    }
