"""Profile CSV text and detect data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module.  The first non-blank record is the header; every later non-blank
record is a data row.  Blank lines are skipped but still counted, so every
reported line number is the exact 1-based physical line on which a record
starts (a quoted field may span several lines).

Dialect
-------
Unless ``delimiter`` is given, it is sniffed from the first 64 KiB of text
among ``,``, ``;``, tab and ``|``, falling back to ``,``.

Value kinds
-----------
Each cell is stripped of surrounding whitespace and classified as ``null``
(empty or one of ``na``, ``n/a``, ``null``, ``none``, case-insensitive),
``bool`` (``true``/``false``/``yes``/``no``, case-insensitive), ``int``,
``float``, ``iso_date`` (``YYYY-MM-DD`` naming a real calendar day) or
``string``.

Column types
------------
Ints count as floats when a column also holds floats.  The column type is the
kind held by a strict majority of the non-null cells, otherwise ``string``
(also used for columns with no non-null cells).  ``min``/``max`` are taken
over the cells conforming to the column type: numbers for ``int``/``float``,
booleans for ``bool`` and strings (ISO dates order chronologically) for
``iso_date`` and ``string``.

Anomalies
---------
``duplicate_header``
    A header name (after stripping) repeats an earlier one.
``ragged_row``
    A data row has fewer or more cells than the header.  Missing cells count
    as nulls; extra cells are ignored by the column profiles.
``high_null``
    A column's null rate is at least ``null_threshold``.
``type_drift``
    A non-null cell does not conform to its column type.

Anomalies are sorted by line (``high_null`` uses the header line), then
column index, then kind.  The report holds only dicts, lists, strings,
numbers, booleans and ``None``, so it is JSON-serializable and deterministic.
"""

import csv
import io
import re
from collections import Counter
from datetime import date

__all__ = ["NULL_TOKENS", "profile_csv"]

NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})

_SNIFF_DELIMITERS = ",;\t|"
_SNIFF_SAMPLE_SIZE = 64 * 1024
_TRUE_TOKENS = frozenset({"true", "yes"})
_FALSE_TOKENS = frozenset({"false", "no"})
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_KIND_ORDER = ("duplicate_header", "high_null", "ragged_row", "type_drift")


def _sniff_delimiter(text: str) -> str:
    try:
        dialect = csv.Sniffer().sniff(text[:_SNIFF_SAMPLE_SIZE], delimiters=_SNIFF_DELIMITERS)
    except csv.Error:
        return ","
    return dialect.delimiter


def _classify(raw: str) -> tuple[str, object]:
    """Return the kind of a cell and its parsed value."""
    value = raw.strip()
    lowered = value.lower()
    if lowered in NULL_TOKENS:
        return "null", None
    if lowered in _TRUE_TOKENS:
        return "bool", True
    if lowered in _FALSE_TOKENS:
        return "bool", False
    if _INT_RE.fullmatch(value):
        return "int", int(value)
    if _FLOAT_RE.fullmatch(value):
        return "float", float(value)
    if _DATE_RE.fullmatch(value):
        try:
            return "iso_date", date.fromisoformat(value).isoformat()
        except ValueError:
            pass
    return "string", raw


def _conforms(kind: str, column_type: str) -> bool:
    return kind == column_type or column_type == "string" or (kind, column_type) == ("int", "float")


def _infer_type(kinds: list[str]) -> str:
    counts = Counter(kinds)
    if counts["float"]:
        counts["float"] += counts.pop("int", 0)
    if not counts:
        return "string"
    kind, count = max(counts.items(), key=lambda item: item[1])
    return kind if count * 2 > len(kinds) else "string"


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, cells)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    next_line = 1
    for cells in reader:
        if cells:
            records.append((next_line, cells))
        next_line = reader.line_num + 1
    return records


def profile_csv(text: str, *, delimiter: str | None = None, null_threshold: float = 0.5) -> dict:
    """Profile CSV ``text`` and return a JSON-serializable report.

    The report has ``dialect`` (``{"delimiter": ...}``), ``header``,
    ``row_count``, ``columns`` (one profile per header column, in column
    order) and ``anomalies``.
    """
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    records = _read_records(text, delimiter)
    report: dict = {
        "dialect": {"delimiter": delimiter},
        "header": [],
        "row_count": 0,
        "columns": [],
        "anomalies": [],
    }
    if not records:
        return report

    header_line, header = records[0]
    rows = records[1:]
    anomalies = []

    first_index: dict[str, int] = {}
    for index, name in enumerate(header):
        key = name.strip()
        if key in first_index:
            anomalies.append(
                {
                    "kind": "duplicate_header",
                    "line": header_line,
                    "column": name,
                    "index": index,
                    "first_index": first_index[key],
                }
            )
        else:
            first_index[key] = index

    width = len(header)
    for line, cells in rows:
        if len(cells) != width:
            anomalies.append(
                {"kind": "ragged_row", "line": line, "index": -1, "expected": width, "actual": len(cells)}
            )

    columns = []
    for index, name in enumerate(header):
        cells = [(line, row[index] if index < len(row) else "") for line, row in rows]
        classified = [(line, raw, *_classify(raw)) for line, raw in cells]
        non_null = [item for item in classified if item[2] != "null"]
        column_type = _infer_type([kind for _, _, kind, _ in non_null])
        null_count = len(classified) - len(non_null)
        null_rate = round(null_count / len(rows), 6) if rows else 0.0

        bounds = []
        for line, raw, kind, value in non_null:
            if not _conforms(kind, column_type):
                anomalies.append(
                    {
                        "kind": "type_drift",
                        "line": line,
                        "column": name,
                        "index": index,
                        "value": raw,
                        "expected": column_type,
                        "actual": kind,
                    }
                )
            elif column_type == "string":
                bounds.append(raw)
            elif column_type == "float":
                bounds.append(float(value))
            else:
                bounds.append(value)

        if rows and null_rate >= null_threshold:
            anomalies.append(
                {"kind": "high_null", "line": header_line, "column": name, "index": index, "null_rate": null_rate}
            )

        columns.append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({raw for _, raw, _, _ in non_null}),
                "min": min(bounds) if bounds else None,
                "max": max(bounds) if bounds else None,
            }
        )

    anomalies.sort(key=lambda item: (item["line"], item["index"], _KIND_ORDER.index(item["kind"])))
    report.update(header=header, row_count=len(rows), columns=columns, anomalies=anomalies)
    return report
