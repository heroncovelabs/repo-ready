"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` takes CSV text and returns a JSON-serializable report.

Dialect
    Unless ``delimiter`` is given, the delimiter and quote character are
    sniffed with :class:`csv.Sniffer` from the candidates ``, ; TAB |``;
    when sniffing fails the report falls back to ``,`` and ``"``.

Rows
    The first non-blank record is the header.  Blank lines are skipped but
    still count towards line numbers.  Every line number is 1-based and points
    at the physical line where a record starts, so quoted fields spanning
    several lines are reported at their first line.  Records shorter than the
    header are padded with nulls; extra cells of longer records are ignored.

Types
    After stripping surrounding whitespace, a cell is null when it is empty or
    one of ``na``, ``n/a``, ``null`` or ``none`` (case-insensitive).  Other
    cells are classified as ``int``, ``float`` (finite decimal or exponent
    notation), ``bool`` (``true``/``false``/``yes``/``no``), ``iso_date``
    (``YYYY-MM-DD``) or ``string``.  A column takes the kind held by most of
    its non-null cells, with ``int`` cells counting towards ``float`` when
    any float is present; ties and all-null columns resolve to ``string``.

Column profiles
    Each column reports ``index``, ``name``, ``type``, ``null_count``,
    ``null_rate`` (rounded to 6 places), ``distinct_count`` of non-null
    values and ``min``/``max`` over the cells that conform to the column type
    (numbers for ``int``/``float``, booleans for ``bool``, ISO strings for
    ``iso_date`` and lexicographic order for ``string``).  Columns are listed
    in header order.

Anomalies
    ``duplicate_header``
        A header name repeats an earlier one; reported at the header line.
    ``ragged_row``
        A record's cell count differs from the header's.
    ``high_null``
        A column's null rate exceeds ``high_null_threshold``; reported at the
        header line.
    ``type_drift``
        A non-null cell does not conform to its column's type.  ``string``
        columns accept every value.

    Every anomaly is a dict with ``kind``, ``line``, ``column`` (0-based
    index, or ``None`` for whole-row anomalies) and ``message``; anomalies are
    sorted by line, column and kind.

Only the Python standard library is used; results are fully deterministic.
"""

import csv
import io
import math
import re
from datetime import date

__all__ = ["TYPES", "profile_csv"]

TYPES = ("int", "float", "bool", "iso_date", "string")

_CANDIDATE_DELIMITERS = ",;\t|"
_NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})
_BOOL_TOKENS = {"true": True, "yes": True, "false": False, "no": False}
_INT_RE = re.compile(r"[+-]?[0-9]+")
_FLOAT_RE = re.compile(r"[+-]?(?:[0-9]+\.[0-9]*|\.[0-9]+|[0-9]+)(?:[eE][+-]?[0-9]+)?")
_DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_ANOMALY_ORDER = ("duplicate_header", "ragged_row", "high_null", "type_drift")


def _is_null(value: str) -> bool:
    return value.lower() in _NULL_TOKENS


def _classify(value: str) -> str:
    """Return the kind of a stripped, non-null cell."""
    if _INT_RE.fullmatch(value):
        return "int"
    if _FLOAT_RE.fullmatch(value) and math.isfinite(float(value)):
        return "float"
    if value.lower() in _BOOL_TOKENS:
        return "bool"
    if _DATE_RE.fullmatch(value):
        try:
            date.fromisoformat(value)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _conforms(kind: str, column_type: str) -> bool:
    if column_type == "string":
        return True
    return kind == column_type or (kind == "int" and column_type == "float")


def _column_type(kinds: list[str]) -> str:
    counts = {kind: kinds.count(kind) for kind in TYPES}
    if counts["float"]:
        counts["float"] += counts.pop("int")
    else:
        counts.pop("float")
    best = max(counts.values())
    if best == 0:
        return "string"
    winners = [kind for kind, count in counts.items() if count == best]
    return winners[0] if len(winners) == 1 else "string"


def _bound_value(value: str, column_type: str) -> object:
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return _BOOL_TOKENS[value.lower()]
    return value


def _sniff_dialect(text: str) -> tuple[str, str]:
    try:
        dialect = csv.Sniffer().sniff(text, delimiters=_CANDIDATE_DELIMITERS)
    except csv.Error:
        return ",", '"'
    return dialect.delimiter, dialect.quotechar or '"'


def _read_records(text: str, delimiter: str, quotechar: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, cells)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, quotechar=quotechar)
    records = []
    previous_end = 0
    for row in reader:
        if row:
            records.append((previous_end + 1, row))
        previous_end = reader.line_num
    return records


def _anomaly(kind: str, line: int, column: int | None, message: str) -> dict:
    return {"kind": kind, "line": line, "column": column, "message": message}


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    high_null_threshold: float = 0.5,
) -> dict:
    """Profile CSV ``text`` and return a deterministic JSON-serializable report.

    The report has ``dialect`` (``delimiter`` and ``quotechar``),
    ``header_line`` (``None`` for empty input), ``row_count``, ``columns``
    and ``anomalies`` as described in the module docstring.
    """
    if delimiter is None:
        delimiter, quotechar = _sniff_dialect(text)
    else:
        quotechar = '"'
    report: dict = {
        "dialect": {"delimiter": delimiter, "quotechar": quotechar},
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "anomalies": [],
    }
    records = _read_records(text, delimiter, quotechar)
    if not records:
        return report

    header_line, header = records[0]
    rows = records[1:]
    width = len(header)
    anomalies = []

    seen: dict[str, int] = {}
    for index, name in enumerate(header):
        if name in seen:
            anomalies.append(_anomaly(
                "duplicate_header", header_line, index,
                f"header {name!r} duplicates column {seen[name]}",
            ))
        else:
            seen[name] = index

    cells_by_column: list[list[tuple[int, str]]] = [[] for _ in header]
    for line, row in rows:
        if len(row) != width:
            anomalies.append(_anomaly(
                "ragged_row", line, None, f"expected {width} fields, got {len(row)}",
            ))
        for index in range(min(width, len(row))):
            value = row[index].strip()
            if not _is_null(value):
                cells_by_column[index].append((line, value))

    columns = []
    for index, name in enumerate(header):
        cells = cells_by_column[index]
        kinds = [_classify(value) for _, value in cells]
        column_type = _column_type(kinds)
        bounds = []
        for (line, value), kind in zip(cells, kinds):
            if _conforms(kind, column_type):
                bounds.append(_bound_value(value, column_type))
            else:
                anomalies.append(_anomaly(
                    "type_drift", line, index,
                    f"column {name!r} expected {column_type}, got {kind} {value!r}",
                ))
        null_count = len(rows) - len(cells)
        null_rate = round(null_count / len(rows), 6) if rows else 0.0
        if null_rate > high_null_threshold:
            anomalies.append(_anomaly(
                "high_null", header_line, index,
                f"column {name!r} null rate {null_rate} exceeds {high_null_threshold}",
            ))
        columns.append({
            "index": index,
            "name": name,
            "type": column_type,
            "null_count": null_count,
            "null_rate": null_rate,
            "distinct_count": len({value for _, value in cells}),
            "min": min(bounds) if bounds else None,
            "max": max(bounds) if bounds else None,
        })

    anomalies.sort(key=lambda a: (
        a["line"],
        -1 if a["column"] is None else a["column"],
        _ANOMALY_ORDER.index(a["kind"]),
    ))
    report.update(header_line=header_line, row_count=len(rows), columns=columns, anomalies=anomalies)
    return report
