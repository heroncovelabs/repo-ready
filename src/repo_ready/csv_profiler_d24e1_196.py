"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` reads CSV text with the standard library :mod:`csv`
module.  The delimiter is sniffed from ``,``, ``;``, tab and ``|`` (falling
back to ``,``) unless one is given.  Blank lines are skipped; the first
non-blank record is the header and every later non-blank record is a data
row.  Line numbers are 1-based physical lines of the text and point at the
line where a record starts, so quoted multi-line fields are handled.

Cell values are stripped of surrounding whitespace and classified as

``null``
    empty, or one of ``na``, ``n/a``, ``null``, ``none`` (case-insensitive);
``bool``
    ``true``, ``false``, ``yes`` or ``no`` (case-insensitive);
``int``
    an optionally signed run of decimal digits;
``float``
    a decimal number with a fraction and/or exponent (no ``nan``/``inf``);
``iso_date``
    a valid calendar date written ``YYYY-MM-DD``;
``string``
    anything else.

A column whose non-null values are all ``int`` is ``int``; one mixing only
``int`` and ``float`` values is ``float``.  Otherwise its type is the most frequent kind (ties go to the more general
kind: ``string``, ``iso_date``, ``bool``, ``float``, ``int``), and every
value of another kind is reported as type drift.  A column with no
non-null values has type ``None``.  ``min``/``max`` cover the values that
conform to the column type; dates and strings compare as text.

Cells missing from short rows count as nulls; cells beyond the header width
are ignored.  Anomalies reported:

``ragged_rows``
    data rows whose field count differs from the header's;
``duplicate_headers``
    header names (after stripping) used by more than one column;
``high_null_columns``
    columns whose null rate is at least ``high_null_threshold``;
``type_drift``
    cells whose kind does not match their column type.

The report is plain dicts, lists, strings, numbers, booleans and ``None``,
so it is JSON-serializable; columns keep header order and anomaly lists are
sorted by line and column position, so output is fully deterministic.
"""

import csv
import io
import re
from collections import Counter
from datetime import date

__all__ = ["NULL_TOKENS", "TYPES", "profile_csv"]

NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})
TYPES = ("int", "float", "bool", "iso_date", "string")

_SNIFF_DELIMITERS = ",;\t|"
_SNIFF_SAMPLE = 65536
_TIE_ORDER = ("string", "iso_date", "bool", "float", "int")
_TRUE = frozenset({"true", "yes"})
_FALSE = frozenset({"false", "no"})
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _classify(value: str) -> str | None:
    """Return the kind of a stripped cell value, or ``None`` for a null."""
    lowered = value.lower()
    if lowered in NULL_TOKENS:
        return None
    if lowered in _TRUE or lowered in _FALSE:
        return "bool"
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value):
        return "float"
    if _DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _conforms(kind: str, column_type: str) -> bool:
    return kind == column_type or (kind == "int" and column_type == "float")


def _infer_type(kinds: Counter) -> str | None:
    if not kinds:
        return None
    if set(kinds) <= {"int", "float"}:
        return "float" if "float" in kinds else "int"
    return max(_TIE_ORDER, key=lambda kind: (kinds[kind], -_TIE_ORDER.index(kind)))


def _convert(value: str, column_type: str) -> object:
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return value.lower() in _TRUE
    return value


def _sniff_delimiter(text: str) -> str:
    try:
        return csv.Sniffer().sniff(text[:_SNIFF_SAMPLE], _SNIFF_DELIMITERS).delimiter
    except csv.Error:
        return ","


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, fields)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    previous_end = 0
    for fields in reader:
        if fields and any(field.strip() for field in fields):
            records.append((previous_end + 1, fields))
        previous_end = reader.line_num
    return records


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = 0.5,
) -> dict:
    """Profile CSV ``text`` and return a JSON-serializable report."""
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    records = _read_records(text, delimiter)
    report: dict = {
        "dialect": {"delimiter": delimiter},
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
    anomalies = report["anomalies"]

    header_line, header = records[0]
    names = [name.strip() for name in header]
    rows = records[1:]
    report["header_line"] = header_line
    report["row_count"] = len(rows)

    positions: dict[str, list[int]] = {}
    for position, name in enumerate(names, start=1):
        positions.setdefault(name, []).append(position)
    for name, cols in positions.items():
        if len(cols) > 1:
            anomalies["duplicate_headers"].append(
                {"name": name, "line": header_line, "positions": cols}
            )
    anomalies["duplicate_headers"].sort(key=lambda item: item["positions"][0])

    for line, fields in rows:
        if len(fields) != len(names):
            anomalies["ragged_rows"].append(
                {"line": line, "expected": len(names), "actual": len(fields)}
            )

    for index, name in enumerate(names):
        cells = []
        for line, fields in rows:
            value = fields[index].strip() if index < len(fields) else ""
            cells.append((line, value, _classify(value)))
        kinds = Counter(kind for _, _, kind in cells if kind is not None)
        column_type = _infer_type(kinds)
        null_count = sum(1 for _, _, kind in cells if kind is None)
        null_rate = round(null_count / len(rows), 6) if rows else 0.0
        conforming = []
        for line, value, kind in cells:
            if kind is None:
                continue
            if _conforms(kind, column_type):
                conforming.append(_convert(value, column_type))
            else:
                anomalies["type_drift"].append(
                    {
                        "line": line,
                        "column": name,
                        "position": index + 1,
                        "expected": column_type,
                        "actual": kind,
                        "value": value,
                    }
                )
        report["columns"].append(
            {
                "name": name,
                "position": index + 1,
                "type": column_type,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({value for _, value, kind in cells if kind is not None}),
                "min": min(conforming) if conforming else None,
                "max": max(conforming) if conforming else None,
            }
        )
        if rows and null_rate >= high_null_threshold:
            anomalies["high_null_columns"].append(
                {"column": name, "position": index + 1, "null_rate": null_rate}
            )

    anomalies["type_drift"].sort(key=lambda item: (item["line"], item["position"]))
    return report
