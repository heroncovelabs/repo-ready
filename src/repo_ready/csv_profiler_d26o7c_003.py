"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module only.  The first non-blank record is the header; every later
non-blank record is a data row.  Blank lines are skipped but still count
towards line numbers, and a quoted field spanning several physical lines is
reported at the line where its record starts.  All line numbers are 1-based.
Malformed quoting raises :class:`ValueError` naming the offending line.

Dialect
-------
Unless ``delimiter`` is given, the delimiter and quote character are sniffed
with :class:`csv.Sniffer` from ``,``, ``;``, tab and ``|``; when sniffing
fails the delimiter falls back to ``,``.

Column profile
--------------
Cells are stripped of surrounding whitespace.  An empty cell or one of
``NA``, ``N/A``, ``NULL`` or ``None`` (case-insensitive) is null.  Every
non-null cell is classified as one of:

``bool``      ``true`` or ``false`` (case-insensitive)
``int``       optional sign followed by digits
``float``     a finite decimal or exponent number that is not an ``int``
``iso_date``  a valid calendar date written ``YYYY-MM-DD``
``string``    anything else

A column's ``type`` is its most frequent kind, where ``int`` cells count as
``float`` when the column holds any ``float`` cell.  Ties go to ``string``
first, then ``float``, ``int``, ``iso_date`` and ``bool``.  A column with no
non-null cells is ``string``.  ``min`` and ``max`` cover the cells that
conform to the column type (numbers numerically, dates and strings
lexicographically, booleans as ``False < True``) and are ``None`` when there
are none.  ``null_rate`` is ``null_count / row_count`` rounded to six places.
Cells missing from a short row count as null; extra cells are ignored.

Anomalies
---------
``ragged_row``        a data row whose cell count differs from the header
``duplicate_header``  a header name already used by an earlier column
``type_drift``        a non-null cell that does not conform to the column
                      type (never reported for ``string`` columns)
``high_null``         a column whose ``null_rate`` is at least
                      ``null_threshold`` (``line`` is ``None``)

Every anomaly is a dict with ``kind``, ``line``, ``column_index`` (0-based or
``None``), ``column`` (name or ``None``) and ``message``.  Anomalies are
sorted by line (``None`` last), then column index, then kind.  The report
lists columns in header order and contains only JSON-serializable values.
"""

import csv
import io
import math
import re
from collections import Counter
from datetime import date

__all__ = ["NULL_TOKENS", "TYPES", "profile_csv"]

NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})
TYPES = ("bool", "int", "float", "iso_date", "string")

_TIE_ORDER = ("string", "float", "int", "iso_date", "bool")
_SNIFF_DELIMITERS = ",;\t|"
_SNIFF_SAMPLE_SIZE = 65536
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _is_null(value: str) -> bool:
    return value.lower() in NULL_TOKENS


def _classify(value: str) -> str:
    """Return the kind of a stripped, non-null cell."""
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


def _convert(value: str, column_type: str) -> object:
    """Return the comparable, JSON-serializable form of a conforming cell."""
    if column_type == "bool":
        return value.lower() == "true"
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    return value


def _infer_type(kinds: Counter) -> str:
    counts = Counter(kinds)
    if "float" in counts and "int" in counts:
        counts["float"] += counts.pop("int")
    if not counts:
        return "string"
    return max(_TIE_ORDER, key=lambda kind: (counts.get(kind, 0), -_TIE_ORDER.index(kind)))


def _sniff_dialect(text: str) -> tuple[str, str]:
    try:
        sniffed = csv.Sniffer().sniff(text[:_SNIFF_SAMPLE_SIZE], delimiters=_SNIFF_DELIMITERS)
    except csv.Error:
        return ",", '"'
    return sniffed.delimiter, sniffed.quotechar or '"'


def _read_records(text: str, delimiter: str, quotechar: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, cells)`` for every non-blank record."""
    reader = csv.reader(
        io.StringIO(text, newline=""), delimiter=delimiter, quotechar=quotechar, strict=True
    )
    records = []
    previous_line = 0
    try:
        for row in reader:
            start_line = previous_line + 1
            previous_line = reader.line_num
            if row and any(cell.strip() for cell in row):
                records.append((start_line, row))
    except csv.Error as exc:
        raise ValueError(f"line {reader.line_num}: {exc}") from exc
    return records


def _anomaly(kind: str, line: int | None, index: int | None, name: str | None, message: str) -> dict:
    return {"kind": kind, "line": line, "column_index": index, "column": name, "message": message}


def profile_csv(text: str, *, delimiter: str | None = None, null_threshold: float = 0.5) -> dict:
    """Profile CSV ``text`` and return a deterministic JSON-serializable report."""
    if delimiter is None:
        delimiter, quotechar = _sniff_dialect(text)
    else:
        quotechar = '"'
    records = _read_records(text, delimiter, quotechar)
    report = {
        "dialect": {"delimiter": delimiter, "quotechar": quotechar},
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "anomalies": [],
    }
    if not records:
        return report

    header_line, header = records[0]
    rows = records[1:]
    width = len(header)
    anomalies = []

    seen_names: dict[str, int] = {}
    for index, raw_name in enumerate(header):
        name = raw_name.strip()
        if name in seen_names:
            anomalies.append(
                _anomaly(
                    "duplicate_header",
                    header_line,
                    index,
                    name,
                    f"header {name!r} duplicates column {seen_names[name]}",
                )
            )
        else:
            seen_names[name] = index

    for line, row in rows:
        if len(row) != width:
            anomalies.append(
                _anomaly("ragged_row", line, None, None, f"expected {width} fields, found {len(row)}")
            )

    columns = []
    for index, raw_name in enumerate(header):
        name = raw_name.strip()
        cells = []
        null_count = 0
        for line, row in rows:
            value = row[index].strip() if index < len(row) else ""
            if _is_null(value):
                null_count += 1
            else:
                cells.append((line, value, _classify(value)))

        column_type = _infer_type(Counter(kind for _, _, kind in cells))
        conforming = []
        for line, value, kind in cells:
            if _conforms(kind, column_type):
                conforming.append(_convert(value, column_type))
            else:
                anomalies.append(
                    _anomaly(
                        "type_drift",
                        line,
                        index,
                        name,
                        f"value {value!r} is {kind}, expected {column_type}",
                    )
                )

        null_rate = round(null_count / len(rows), 6) if rows else 0.0
        if rows and null_rate >= null_threshold:
            anomalies.append(
                _anomaly(
                    "high_null",
                    None,
                    index,
                    name,
                    f"null rate {null_rate} is at least {null_threshold}",
                )
            )

        columns.append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({value for _, value, _ in cells}),
                "min": min(conforming) if conforming else None,
                "max": max(conforming) if conforming else None,
            }
        )

    anomalies.sort(
        key=lambda item: (
            item["line"] is None,
            item["line"] or 0,
            -1 if item["column_index"] is None else item["column_index"],
            item["kind"],
        )
    )
    report["header_line"] = header_line
    report["row_count"] = len(rows)
    report["columns"] = columns
    report["anomalies"] = anomalies
    return report
