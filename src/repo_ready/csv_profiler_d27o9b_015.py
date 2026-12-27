"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard :mod:`csv` module and
treats the first non-blank record as the header.  Blank lines are skipped but
still counted, so every line number in the report is the exact 1-based
physical line on which a record starts (quoted fields may span lines).

Dialect
-------
Unless ``delimiter`` is given, it is detected from the first line: of
``,``, ``;``, tab and ``|``, the one that splits the line into the most
fields wins, earlier candidates winning ties.  The quote character is ``"``.

Value kinds
-----------
Cells are stripped of surrounding whitespace.  An empty cell or one of
``NA``, ``N/A``, ``null`` and ``none`` (case-insensitive) is null; cells
missing from short rows are null too.  Every other cell has one kind:

``bool``      ``true`` or ``false`` (case-insensitive)
``int``       optional sign and decimal digits
``float``     decimal or exponent notation (``nan``/``inf`` are strings)
``iso_date``  a valid calendar date written ``YYYY-MM-DD``
``string``    anything else

Column type
-----------
A column whose kinds are all ``int`` is ``int``; all ``int``/``float`` is
``float``.  Otherwise the kind matching the most values wins (``int`` values
also match ``float`` when the column has any ``float``), with ties going to
``string``, then ``iso_date``, ``bool``, ``float``, ``int``.  A column with no
values at all is ``string``.
``min``/``max`` cover the values that match the column type: numbers for
``int``/``float``, booleans for ``bool`` and text for ``iso_date``/``string``.

Anomalies
---------
``ragged_row``
    A data record has more or fewer fields than the header.
``duplicate_header``
    A header name (after stripping) repeats an earlier one; reported at each
    repeat.
``type_drift``
    A cell's kind does not match its non-``string`` column type.
``high_null``
    A column's null rate exceeds ``null_threshold``; column-level, so its
    ``line`` is ``None``.

Each anomaly has ``kind``, ``line``, ``column`` (name or ``None``),
``position`` (1-based column number or ``None``) and ``message``.  Columns
are reported in header order and anomalies are sorted by line, position and
kind, with column-level anomalies last.  The report contains only dicts,
lists, strings, numbers, booleans and ``None``, so it is JSON-serializable.
"""

import csv
import io
import re
from collections import Counter
from datetime import date

__all__ = ["CANDIDATE_DELIMITERS", "NULL_TOKENS", "TYPE_NAMES", "profile_csv"]

CANDIDATE_DELIMITERS = (",", ";", "\t", "|")
NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})
TYPE_NAMES = ("int", "float", "bool", "iso_date", "string")

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
# Lowest priority first: on a tie the later (more general) type wins.
_TIE_ORDER = ("int", "float", "bool", "iso_date", "string")


def _is_null(cell: str) -> bool:
    return cell.lower() in NULL_TOKENS


def _kind(cell: str) -> str:
    if cell.lower() in ("true", "false"):
        return "bool"
    if _INT_RE.fullmatch(cell):
        return "int"
    if _FLOAT_RE.fullmatch(cell):
        return "float"
    if _DATE_RE.fullmatch(cell):
        try:
            date.fromisoformat(cell)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def _matches(kind: str, column_type: str) -> bool:
    if column_type == "string":
        return True
    return kind == column_type or (kind == "int" and column_type == "float")


def _column_type(kinds: Counter) -> str:
    if not kinds:
        return "string"
    if set(kinds) <= {"int", "float"}:
        return "float" if "float" in kinds else "int"

    def score(column_type: str) -> tuple[int, int]:
        matched = kinds[column_type] + (kinds["int"] if column_type == "float" and kinds["float"] else 0)
        return matched, _TIE_ORDER.index(column_type)

    return max(_TIE_ORDER, key=score)


def _convert(cell: str, column_type: str) -> int | float | bool | str:
    if column_type == "int":
        return int(cell)
    if column_type == "float":
        return float(cell)
    if column_type == "bool":
        return cell.lower() == "true"
    return cell


def _detect_delimiter(text: str) -> str:
    first_line = text.splitlines()[0] if text else ""

    def field_count(delimiter: str) -> int:
        return len(next(csv.reader([first_line], delimiter=delimiter), []))

    best = max(CANDIDATE_DELIMITERS, key=lambda d: (field_count(d), -CANDIDATE_DELIMITERS.index(d)))
    return best if field_count(best) > 1 else ","


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, stripped_cells)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, quotechar='"')
    records = []
    previous_line = 0
    for row in reader:
        start_line = previous_line + 1
        previous_line = reader.line_num
        if row:
            records.append((start_line, [cell.strip() for cell in row]))
    return records


def _anomaly(kind: str, line: int | None, column: str | None, position: int | None, message: str) -> dict:
    return {"kind": kind, "line": line, "column": column, "position": position, "message": message}


def profile_csv(text: str, *, delimiter: str | None = None, null_threshold: float = 0.5) -> dict:
    """Profile CSV ``text`` and return a deterministic JSON-serializable report.

    The report has ``dialect`` (``delimiter`` and ``quotechar``),
    ``header_line`` (``None`` for empty input), ``row_count`` (data records),
    ``columns`` in header order and sorted ``anomalies``; see the module
    docstring for details.
    """
    text = text.removeprefix("\N{BYTE ORDER MARK}")
    if delimiter is None:
        delimiter = _detect_delimiter(text)
    report: dict = {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "anomalies": [],
    }
    records = _read_records(text, delimiter)
    if not records:
        return report

    header_line, header = records[0]
    rows = records[1:]
    anomalies = []

    first_position: dict[str, int] = {}
    for position, name in enumerate(header, start=1):
        if name in first_position:
            message = f"duplicate header {name!r} (first at column {first_position[name]})"
            anomalies.append(_anomaly("duplicate_header", header_line, name, position, message))
        else:
            first_position[name] = position

    for line, row in rows:
        if len(row) != len(header):
            message = f"expected {len(header)} fields, found {len(row)}"
            anomalies.append(_anomaly("ragged_row", line, None, None, message))

    columns = []
    for index, name in enumerate(header):
        position = index + 1
        cells = [(line, row[index]) for line, row in rows if index < len(row) and not _is_null(row[index])]
        kinds = [(line, cell, _kind(cell)) for line, cell in cells]
        column_type = _column_type(Counter(kind for _, _, kind in kinds))
        null_count = len(rows) - len(cells)
        null_rate = round(null_count / len(rows), 6) if rows else 0.0

        matching = []
        for line, cell, kind in kinds:
            if _matches(kind, column_type):
                matching.append(_convert(cell, column_type))
            else:
                message = f"value {cell!r} is {kind}, column type is {column_type}"
                anomalies.append(_anomaly("type_drift", line, name, position, message))

        if rows and null_rate > null_threshold:
            message = f"null rate {null_rate} exceeds {null_threshold}"
            anomalies.append(_anomaly("high_null", None, name, position, message))

        columns.append(
            {
                "name": name,
                "position": position,
                "type": column_type,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({cell for _, cell in cells}),
                "min": min(matching) if matching else None,
                "max": max(matching) if matching else None,
            }
        )

    anomalies.sort(key=lambda a: (a["line"] is None, a["line"] or 0, a["position"] or 0, a["kind"]))
    report.update(header_line=header_line, row_count=len(rows), columns=columns, anomalies=anomalies)
    return report
