"""Profile CSV text: infer the dialect and column schema, and flag anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module only.  The first non-blank record is the header; every later
non-blank record is a data row.  Blank lines are skipped but still counted,
so every reported line number is the exact 1-based physical line on which a
record starts (a quoted field may span several lines).

Values
------
Cells are stripped of surrounding whitespace.  A cell is *null* when it is
empty or one of ``NA``, ``N/A``, ``null`` or ``none`` (case-insensitive).
Missing cells of a short row count as nulls; extra cells of a long row are
ignored.  Every other cell is classified, in this order, as:

``bool``      ``true`` or ``false`` (case-insensitive)
``int``       optional sign followed by decimal digits
``float``     a finite decimal or exponent number such as ``-1.5`` or ``2e3``
``iso_date``  a valid calendar date written ``YYYY-MM-DD``
``string``    anything else

Columns
-------
A column's type is its most frequent value kind, with ``int`` values also
counting towards ``float`` when both appear (an int/float mix is ``float``).
Ties are resolved in the order ``int``, ``float``, ``bool``, ``iso_date``,
``string``.  A column with no non-null value is ``string``.  ``min`` and
``max`` are taken over the values that conform to the column type: numbers
for ``int``/``float``, booleans for ``bool`` and ISO strings for
``iso_date`` and ``string``.  ``distinct_count`` counts distinct non-null
cell texts and ``null_rate`` is ``null_count / row_count`` rounded to six
decimals (``0.0`` when there are no rows).

Issues
------
``duplicate_header``  a header name already used by an earlier column
``ragged_row``        a row whose cell count differs from the header's
``high_null``         a column whose null rate is at least the threshold
                      (reported on the header line)
``type_drift``        a cell whose kind does not conform to its column type

The report is a plain dict of JSON-serializable values.  Columns keep their
header order and issues are sorted by line, kind and column index, so equal
input always yields an identical report.
"""

import csv
import io
import re
from collections import Counter
from datetime import date

__all__ = ["COLUMN_TYPES", "NULL_TOKENS", "profile_csv"]

COLUMN_TYPES = ("int", "float", "bool", "iso_date", "string")
NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})
CANDIDATE_DELIMITERS = ",;\t|"

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_ISSUE_ORDER = ("duplicate_header", "high_null", "ragged_row", "type_drift")


def _is_null(cell: str) -> bool:
    return cell.lower() in NULL_TOKENS


def _classify(cell: str) -> str:
    """Return the value kind of a stripped, non-null cell."""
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


def _conforms(kind: str, column_type: str) -> bool:
    return kind == column_type or (kind == "int" and column_type == "float")


def _infer_type(kinds: Counter) -> str:
    if not kinds:
        return "string"
    scores = dict(kinds)
    if "int" in scores and "float" in scores:
        scores["float"] += scores.pop("int")
    return max(COLUMN_TYPES, key=lambda kind: (scores.get(kind, 0), -COLUMN_TYPES.index(kind)))


def _convert(cell: str, column_type: str) -> object:
    if column_type == "int":
        return int(cell)
    if column_type == "float":
        return float(cell)
    if column_type == "bool":
        return cell.lower() == "true"
    return cell


def _sniff_delimiter(text: str) -> str:
    sample = "\n".join(line for line in text.splitlines() if line.strip())
    try:
        return csv.Sniffer().sniff(sample, delimiters=CANDIDATE_DELIMITERS).delimiter
    except csv.Error:
        return ","


def _read_records(text: str, delimiter: str) -> list[tuple[int, list[str]]]:
    """Return ``(start_line, cells)`` for every non-blank record."""
    reader = csv.reader(io.StringIO(text), delimiter=delimiter, quotechar='"')
    records = []
    next_line = 1
    for row in reader:
        if any(cell.strip() for cell in row):
            records.append((next_line, [cell.strip() for cell in row]))
        next_line = reader.line_num + 1
    return records


def _issue(kind: str, line: int, column: int | None, message: str) -> dict:
    return {"kind": kind, "line": line, "column": column, "message": message}


def profile_csv(
    text: str,
    *,
    delimiter: str | None = None,
    null_rate_threshold: float = 0.5,
) -> dict:
    """Profile CSV ``text`` and return a deterministic JSON-serializable report.

    ``delimiter`` is sniffed among ``, ; TAB |`` when not given (falling back
    to a comma).  Columns whose null rate is at least ``null_rate_threshold``
    are reported as ``high_null``.
    """
    text = text.removeprefix("\N{ZERO WIDTH NO-BREAK SPACE}")  # byte order mark
    if delimiter is None:
        delimiter = _sniff_delimiter(text)
    records = _read_records(text, delimiter)
    report: dict = {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "issues": [],
    }
    if not records:
        return report

    header_line, header = records[0]
    rows = records[1:]
    issues = []

    first_seen: dict[str, int] = {}
    for index, name in enumerate(header):
        if name in first_seen:
            issues.append(
                _issue(
                    "duplicate_header",
                    header_line,
                    index,
                    f"header {name!r} duplicates column {first_seen[name]}",
                )
            )
        else:
            first_seen[name] = index

    for line, cells in rows:
        if len(cells) != len(header):
            issues.append(
                _issue(
                    "ragged_row",
                    line,
                    None,
                    f"row has {len(cells)} cells, header has {len(header)}",
                )
            )

    columns = []
    for index, name in enumerate(header):
        values = [(line, cells[index] if index < len(cells) else "") for line, cells in rows]
        present = [(line, cell, _classify(cell)) for line, cell in values if not _is_null(cell)]
        column_type = _infer_type(Counter(kind for _, _, kind in present))
        null_count = len(values) - len(present)
        null_rate = round(null_count / len(values), 6) if values else 0.0

        conforming = []
        for line, cell, kind in present:
            if _conforms(kind, column_type):
                conforming.append(_convert(cell, column_type))
            else:
                issues.append(
                    _issue(
                        "type_drift",
                        line,
                        index,
                        f"value {cell!r} is {kind}, column {name!r} is {column_type}",
                    )
                )
        if values and null_rate >= null_rate_threshold:
            issues.append(
                _issue(
                    "high_null",
                    header_line,
                    index,
                    f"column {name!r} null rate {null_rate} >= {null_rate_threshold}",
                )
            )

        columns.append(
            {
                "index": index,
                "name": name,
                "type": column_type,
                "null_count": null_count,
                "null_rate": null_rate,
                "distinct_count": len({cell for _, cell, _ in present}),
                "min": min(conforming) if conforming else None,
                "max": max(conforming) if conforming else None,
            }
        )

    issues.sort(
        key=lambda issue: (
            issue["line"],
            _ISSUE_ORDER.index(issue["kind"]),
            -1 if issue["column"] is None else issue["column"],
        )
    )
    report.update(header_line=header_line, row_count=len(rows), columns=columns, issues=issues)
    return report
