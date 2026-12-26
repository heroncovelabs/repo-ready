"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` reads CSV text with the standard library :mod:`csv`
module.  The first non-blank record is the header; every later non-blank
record is a data row.  Blank lines are skipped but still count towards line
numbers, and a record whose quoted field spans several physical lines is
reported at the line where it starts.  All line numbers are 1-based.

Dialect
-------
The delimiter is sniffed from ``,``, ``;``, tab and ``|`` unless one is
passed explicitly; when sniffing fails ``,`` is used.

Value kinds
-----------
Cell values are stripped of surrounding whitespace.  A value is ``null`` when
it is empty or one of ``na``, ``n/a``, ``null``, ``none`` (case-insensitive);
cells missing from short rows are also null.  Other values are classified as
``bool`` (``true``/``false``), ``int``, ``float`` (decimal or exponent
notation, no ``nan``/``inf``), ``iso_date`` (a valid ``YYYY-MM-DD`` date) or
``string``.

Column type
-----------
A column's type is its most frequent value kind, where ``int`` values count
as ``float`` when the column holds any floats.  Ties go to the more general
kind (``string`` > ``float`` > ``int`` > ``iso_date`` > ``bool``).  A column
without non-null values is ``string``.  ``min``/``max`` are computed over the
values that conform to the column type: numbers for ``int``/``float``,
booleans for ``bool``, and ISO strings or lexicographic order otherwise.

Anomalies
---------
``ragged_rows``
    Data rows whose field count differs from the header's.  Extra fields are
    ignored when profiling.
``duplicate_headers``
    Header names (after stripping) used by more than one column.
``high_null_columns``
    Columns whose null rate exceeds ``null_threshold``.
``type_drift``
    Non-null cells whose kind does not conform to the column type.  Every
    kind conforms to ``string`` and ``int`` conforms to ``float``.

The report contains only JSON-serializable values, columns appear in header
order and every anomaly list has a fixed sort order, so equal inputs always
produce equal reports.
"""

import csv
import io
import re
from collections import Counter
from datetime import date

__all__ = ["NULL_TOKENS", "classify_value", "profile_csv"]

NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})
SNIFF_DELIMITERS = ",;\t|"
DEFAULT_DELIMITER = ","
SNIFF_SAMPLE_LINES = 50

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+(?:\.\d*)?[eE][+-]?\d+|\.\d+[eE][+-]?\d+)")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")

# Tie-break order for the dominant kind: earlier entries are more general.
_KIND_PRECEDENCE = ("string", "float", "int", "iso_date", "bool")


def classify_value(value: str) -> str:
    """Return the kind of a single cell value (``null`` or a column type)."""
    text = value.strip()
    lowered = text.lower()
    if lowered in NULL_TOKENS:
        return "null"
    if lowered in ("true", "false"):
        return "bool"
    if _INT_RE.fullmatch(text):
        return "int"
    if _FLOAT_RE.fullmatch(text):
        return "float"
    if _DATE_RE.fullmatch(text):
        try:
            date.fromisoformat(text)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _conforms(kind: str, column_type: str) -> bool:
    return kind == column_type or column_type == "string" or (kind == "int" and column_type == "float")


def _infer_type(kinds: Counter) -> str:
    counts = Counter(kinds)
    if counts["float"] and counts["int"]:
        counts["float"] += counts.pop("int")
    counts = +counts
    if not counts:
        return "string"
    return max(_KIND_PRECEDENCE, key=lambda kind: (counts[kind], -_KIND_PRECEDENCE.index(kind)))


def _typed(value: str, column_type: str) -> object:
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return value.lower() == "true"
    return value


def _sniff_delimiter(text: str) -> str:
    sample = "\n".join(text.splitlines()[:SNIFF_SAMPLE_LINES])
    try:
        return csv.Sniffer().sniff(sample, delimiters=SNIFF_DELIMITERS).delimiter
    except csv.Error:
        return DEFAULT_DELIMITER


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    previous_end = 0
    for fields in reader:
        if fields:
            records.append((previous_end + 1, fields))
        previous_end = reader.line_num
    return records


def _profile_column(index: int, name: str, cells: list[tuple[int, str]], row_count: int):
    """Return the column profile and its type-drift anomalies."""
    kinds = [(line, value, classify_value(value)) for line, value in cells]
    non_null = [(line, value, kind) for line, value, kind in kinds if kind != "null"]
    column_type = _infer_type(Counter(kind for _, _, kind in non_null))
    null_count = row_count - len(non_null)

    conforming = [_typed(value, column_type) for _, value, kind in non_null if _conforms(kind, column_type)]
    profile = {
        "index": index,
        "name": name,
        "type": column_type,
        "null_count": null_count,
        "null_rate": round(null_count / row_count, 6) if row_count else 0.0,
        "distinct_count": len({value for _, value, _ in non_null}),
        "min": min(conforming) if conforming else None,
        "max": max(conforming) if conforming else None,
    }
    drift = [
        {
            "line": line,
            "column": name,
            "column_index": index,
            "value": value,
            "expected": column_type,
            "actual": kind,
        }
        for line, value, kind in non_null
        if not _conforms(kind, column_type)
    ]
    return profile, drift


def profile_csv(text: str, *, delimiter: str | None = None, null_threshold: float = 0.5) -> dict:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report."""
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    records = _read_records(text, delimiter)
    anomalies = {"ragged_rows": [], "duplicate_headers": [], "high_null_columns": [], "type_drift": []}
    report = {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header_line": None,
        "row_count": 0,
        "column_count": 0,
        "columns": [],
        "anomalies": anomalies,
    }
    if not records:
        return report

    header_line, raw_header = records[0]
    header = [name.strip() for name in raw_header]
    rows = records[1:]
    report.update(header_line=header_line, row_count=len(rows), column_count=len(header))

    positions: dict[str, list[int]] = {}
    for index, name in enumerate(header, start=1):
        positions.setdefault(name, []).append(index)
    anomalies["duplicate_headers"] = [
        {"name": name, "columns": indexes, "line": header_line}
        for name, indexes in sorted(positions.items(), key=lambda item: item[1][0])
        if len(indexes) > 1
    ]

    anomalies["ragged_rows"] = [
        {"line": line, "expected": len(header), "actual": len(fields)}
        for line, fields in rows
        if len(fields) != len(header)
    ]

    drift = []
    for index, name in enumerate(header, start=1):
        cells = [(line, fields[index - 1].strip()) for line, fields in rows if index <= len(fields)]
        profile, column_drift = _profile_column(index, name, cells, len(rows))
        report["columns"].append(profile)
        drift.extend(column_drift)
        if profile["null_rate"] > null_threshold:
            anomalies["high_null_columns"].append(
                {"column": name, "column_index": index, "null_rate": profile["null_rate"]}
            )
    anomalies["type_drift"] = sorted(drift, key=lambda item: (item["line"], item["column_index"]))
    return report
