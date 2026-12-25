"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module and returns a JSON-serializable report.

Dialect
-------
The delimiter is detected with :class:`csv.Sniffer`, restricted to ``,``,
``;``, tab and ``|``; when sniffing fails the delimiter falls back to ``,``.
An explicit ``delimiter`` argument skips detection.

Schema
------
The first non-blank record is the header.  Every cell is stripped of
surrounding whitespace and classified as one of:

``null``
    Empty, or one of ``null_tokens`` (case-insensitive).
``int``
    Optional sign followed by digits, e.g. ``-42``.
``float``
    Decimal or exponent notation, e.g. ``3.5``, ``.5`` or ``1e-3``.
``bool``
    ``true``, ``false``, ``yes`` or ``no`` (case-insensitive).
``iso_date``
    A valid calendar date in ``YYYY-MM-DD`` form.
``string``
    Anything else.

A column's type is the kind shared by strictly more than half of its non-null
cells, where ``int`` cells count as ``float`` once the column holds any
``float`` cell.  Without such a majority (or without any non-null cell) the
type is ``string``.  ``min`` and ``max`` are computed over cells conforming to
the column type: numbers for ``int``/``float``, booleans for ``bool`` and ISO
strings for ``iso_date`` and ``string``.  ``distinct_count`` counts distinct
stripped non-null values and ``null_rate`` is ``null_count / row_count``
rounded to six decimals.  Cells missing from short rows count as null.

Anomalies
---------
``duplicate_header``
    A header name repeats an earlier one; reported at each repeat.
``ragged_row``
    A data record has a different number of fields than the header.
``high_null``
    A column's null rate exceeds ``high_null_threshold``; reported at the
    header line.
``type_drift``
    A non-null cell does not conform to its column's non-``string`` type.

Every anomaly is a dict with ``kind``, 1-based physical ``line`` (the line a
record starts on), 1-based ``column`` position (``None`` for whole-row
issues) and ``message``.  Anomalies are sorted by line, column and kind;
columns are listed in header order.
"""

import csv
import io
import re
from datetime import date
from typing import Any, Dict, Iterable, List, Optional, Tuple

DEFAULT_NULL_TOKENS = ("", "na", "n/a", "null", "none")
SNIFF_DELIMITERS = ",;\t|"
SNIFF_SAMPLE_SIZE = 65536

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_BOOL_VALUES = {"true": True, "yes": True, "false": False, "no": False}


def classify(value: str, null_tokens: Iterable[str] = DEFAULT_NULL_TOKENS) -> str:
    """Return the kind of a single cell: ``null`` or one of the column types."""
    text = value.strip()
    lowered = text.lower()
    if lowered in {token.lower() for token in null_tokens} or not text:
        return "null"
    if _INT_RE.fullmatch(text):
        return "int"
    if _FLOAT_RE.fullmatch(text):
        return "float"
    if lowered in _BOOL_VALUES:
        return "bool"
    if _DATE_RE.fullmatch(text):
        try:
            date.fromisoformat(text)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _conforms(kind: str, column_type: str) -> bool:
    return kind == column_type or (kind == "int" and column_type == "float")


def _convert(text: str, column_type: str) -> Any:
    if column_type == "int":
        return int(text)
    if column_type == "float":
        return float(text)
    if column_type == "bool":
        return _BOOL_VALUES[text.lower()]
    return text


def _infer_type(kinds: List[str]) -> str:
    present = [kind for kind in kinds if kind != "null"]
    if not present:
        return "string"
    if "float" in present:
        present = ["float" if kind == "int" else kind for kind in present]
    for candidate in ("int", "float", "bool", "iso_date", "string"):
        if present.count(candidate) * 2 > len(present):
            return candidate
    return "string"


def _detect_delimiter(text: str) -> str:
    try:
        dialect = csv.Sniffer().sniff(text[:SNIFF_SAMPLE_SIZE], delimiters=SNIFF_DELIMITERS)
    except csv.Error:
        return ","
    return dialect.delimiter


def _read_records(text: str, delimiter: str) -> List[Tuple[int, List[str]]]:
    """Return non-blank records paired with the 1-based line they start on."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    start = 1
    for row in reader:
        if row:
            records.append((start, row))
        start = reader.line_num + 1
    return records


def _anomaly(kind: str, line: int, column: Optional[int], message: str) -> Dict[str, Any]:
    return {"kind": kind, "line": line, "column": column, "message": message}


def profile_csv(
    text: str,
    *,
    delimiter: Optional[str] = None,
    null_tokens: Iterable[str] = DEFAULT_NULL_TOKENS,
    high_null_threshold: float = 0.5,
) -> Dict[str, Any]:
    """Profile CSV ``text`` and return a deterministic JSON-serializable report."""
    null_tokens = tuple(null_tokens)
    if delimiter is None:
        delimiter = _detect_delimiter(text)
    records = _read_records(text, delimiter)
    report: Dict[str, Any] = {
        "dialect": {"delimiter": delimiter},
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "anomalies": [],
    }
    if not records:
        return report

    header_line, header = records[0]
    rows = records[1:]
    anomalies = []

    seen = set()
    for position, name in enumerate(header, start=1):
        if name in seen:
            anomalies.append(
                _anomaly("duplicate_header", header_line, position, f"duplicate header name {name!r}")
            )
        seen.add(name)

    width = len(header)
    for line, row in rows:
        if len(row) != width:
            anomalies.append(
                _anomaly("ragged_row", line, None, f"expected {width} fields, found {len(row)}")
            )

    columns = []
    for index, name in enumerate(header):
        cells = [(line, row[index].strip() if index < len(row) else "") for line, row in rows]
        kinds = [classify(cell, null_tokens) for _, cell in cells]
        column_type = _infer_type(kinds)
        null_count = kinds.count("null")
        null_rate = round(null_count / len(rows), 6) if rows else 0.0
        values = []
        for (line, cell), kind in zip(cells, kinds):
            if kind == "null":
                continue
            if column_type == "string" or _conforms(kind, column_type):
                values.append(_convert(cell, column_type))
            else:
                anomalies.append(
                    _anomaly(
                        "type_drift",
                        line,
                        index + 1,
                        f"column {name!r} expected {column_type}, found {kind} value {cell!r}",
                    )
                )
        if rows and null_rate > high_null_threshold:
            anomalies.append(
                _anomaly(
                    "high_null",
                    header_line,
                    index + 1,
                    f"column {name!r} null rate {null_rate} exceeds {high_null_threshold}",
                )
            )
        columns.append(
            {
                "index": index + 1,
                "name": name,
                "type": column_type,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({cell for (_, cell), kind in zip(cells, kinds) if kind != "null"}),
                "min": min(values) if values else None,
                "max": max(values) if values else None,
            }
        )

    anomalies.sort(key=lambda item: (item["line"], item["column"] or 0, item["kind"]))
    report.update(header_line=header_line, row_count=len(rows), columns=columns, anomalies=anomalies)
    return report
