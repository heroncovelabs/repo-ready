"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module only.  The first non-blank record is the header; every later
non-blank record is a data row.  Blank (empty or whitespace-only) lines are
skipped.

Dialect
-------
Unless ``delimiter`` is given, the delimiter is sniffed with
:class:`csv.Sniffer` among ``,``, ``;``, tab and ``|``; ``,`` is used when
sniffing fails.

Column schema
-------------
A cell is null when, after stripping whitespace, it is empty or one of
``NA``, ``N/A``, ``NULL``, ``None`` (case-insensitive).  Cells missing from
short rows count as null; extra cells in long rows are ignored.  Every
non-null cell is classified as one of:

``int``       optional sign followed by digits, e.g. ``-42``
``float``     decimal or exponent notation, e.g. ``3.5``, ``1e-3``
``bool``      ``true`` or ``false`` (case-insensitive)
``iso_date``  a valid calendar date written ``YYYY-MM-DD``
``string``    anything else

A column's type is its most common cell kind, where ``int`` cells count
towards ``float`` when the column holds any float.  Ties go to the earlier
kind in the list above, and an all-null column is ``string``.  ``min`` and
``max`` cover the non-null cells that conform to the column type (numbers
compare numerically, dates and strings lexicographically, ``False < True``)
and are ``None`` when there are none.  ``distinct_count`` counts distinct
stripped non-null values.

Anomalies
---------
``ragged_row``        a data row whose cell count differs from the header
``duplicate_header``  a header name used by more than one column
``high_null``         a column whose null rate exceeds ``null_threshold``
``type_drift``        a non-null cell that does not conform to its column
                      type (a ``string`` column accepts every cell)

Every anomaly carries the exact 1-based physical line where its record
starts; column-level anomalies point at the header line.  Anomalies are
sorted by line, then column position, then kind.

The report is a plain dict of JSON-serializable values with columns in
header order; identical input always yields an identical report.
"""

import csv
import datetime
import io
import re

__all__ = ["NULL_TOKENS", "TYPE_ORDER", "classify_value", "profile_csv"]

TYPE_ORDER = ("int", "float", "bool", "iso_date", "string")
NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})

_CANDIDATE_DELIMITERS = ",;\t|"
_ANOMALY_ORDER = ("ragged_row", "duplicate_header", "high_null", "type_drift")
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _is_null(value):
    return value.strip().lower() in NULL_TOKENS


def classify_value(value):
    """Return the kind of a non-null cell: one of :data:`TYPE_ORDER`."""
    text = value.strip()
    if _INT_RE.fullmatch(text):
        return "int"
    if _FLOAT_RE.fullmatch(text):
        return "float"
    if text.lower() in ("true", "false"):
        return "bool"
    if _DATE_RE.fullmatch(text):
        try:
            datetime.date.fromisoformat(text)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _convert(text, column_type):
    if column_type == "int":
        return int(text)
    if column_type == "float":
        return float(text)
    if column_type == "bool":
        return text.lower() == "true"
    return text


def _conforms(kind, column_type):
    return column_type in (kind, "string") or (kind, column_type) == ("int", "float")


def _dominant_type(kind_counts):
    counts = dict(kind_counts)
    if counts.get("float"):
        counts["float"] += counts.pop("int", 0)
    best = "string"
    best_count = 0
    for kind in TYPE_ORDER:
        if counts.get(kind, 0) > best_count:
            best, best_count = kind, counts[kind]
    return best


def _sniff_delimiter(text):
    try:
        return csv.Sniffer().sniff(text, delimiters=_CANDIDATE_DELIMITERS).delimiter
    except csv.Error:
        return ","


def _read_records(text, delimiter):
    """Yield ``(start_line, cells)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    previous_end = 0
    for cells in reader:
        start = previous_end + 1
        previous_end = reader.line_num
        if len(cells) > 1 or (cells and cells[0].strip()):
            yield start, cells


def _anomaly(kind, line, column_index, column, message, **details):
    entry = {
        "kind": kind,
        "line": line,
        "column_index": column_index,
        "column": column,
        "message": message,
    }
    entry.update(details)
    return entry


def profile_csv(text, *, delimiter=None, null_threshold=0.5):
    """Profile CSV ``text`` and return a deterministic report dict.

    The report has ``dialect`` (``delimiter``), ``row_count``, ``columns``
    (one profile per header column, in order) and ``anomalies``.
    """
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    records = list(_read_records(text, delimiter))
    report = {
        "dialect": {"delimiter": delimiter},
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

    positions = {}
    for index, name in enumerate(header):
        positions.setdefault(name, []).append(index)
    for name, indices in positions.items():
        if len(indices) > 1:
            anomalies.append(
                _anomaly(
                    "duplicate_header",
                    header_line,
                    indices[0],
                    name,
                    f"header {name!r} appears at columns {indices}",
                    indices=indices,
                )
            )

    for line, cells in rows:
        if len(cells) != width:
            anomalies.append(
                _anomaly(
                    "ragged_row",
                    line,
                    None,
                    None,
                    f"expected {width} fields, found {len(cells)}",
                    expected=width,
                    found=len(cells),
                )
            )

    columns = []
    for index, name in enumerate(header):
        cells = [
            (line, row[index].strip())
            for line, row in rows
            if index < len(row) and not _is_null(row[index])
        ]
        kinds = [(line, value, classify_value(value)) for line, value in cells]
        kind_counts = {}
        for _, _, kind in kinds:
            kind_counts[kind] = kind_counts.get(kind, 0) + 1
        column_type = _dominant_type(kind_counts)

        conforming = []
        for line, value, kind in kinds:
            if _conforms(kind, column_type):
                conforming.append(_convert(value, column_type))
            else:
                anomalies.append(
                    _anomaly(
                        "type_drift",
                        line,
                        index,
                        name,
                        f"expected {column_type}, found {kind} {value!r}",
                        expected=column_type,
                        found=kind,
                        value=value,
                    )
                )

        null_count = len(rows) - len(cells)
        null_rate = null_count / len(rows) if rows else 0.0
        if null_rate > null_threshold:
            anomalies.append(
                _anomaly(
                    "high_null",
                    header_line,
                    index,
                    name,
                    f"null rate {null_rate:.4f} exceeds {null_threshold}",
                    null_rate=null_rate,
                )
            )

        columns.append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({value for _, value in cells}),
                "min": min(conforming) if conforming else None,
                "max": max(conforming) if conforming else None,
                "type_counts": {k: kind_counts[k] for k in TYPE_ORDER if k in kind_counts},
            }
        )

    anomalies.sort(
        key=lambda a: (
            a["line"],
            -1 if a["column_index"] is None else a["column_index"],
            _ANOMALY_ORDER.index(a["kind"]),
        )
    )
    report["row_count"] = len(rows)
    report["columns"] = columns
    report["anomalies"] = anomalies
    return report
