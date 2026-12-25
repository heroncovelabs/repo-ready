"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

:func:`profile_csv` parses CSV text with the standard library :mod:`csv`
module, treats the first non-blank record as the header and returns a
JSON-serializable report.  Blank lines (empty or whitespace only) are skipped
but still counted for line numbers.

Value kinds
-----------
Every cell is stripped of surrounding whitespace and classified as one of:

``null``
    Empty, or one of ``na``, ``n/a``, ``null``, ``none`` (case-insensitive).
    Cells missing from short (ragged) rows also count as null.
``int``
    Optional sign followed by decimal digits.
``float``
    Decimal or exponent notation (``1.5``, ``.5``, ``2e3``).  ``nan`` and
    ``inf`` are not numbers here.
``bool``
    ``true`` or ``false`` (case-insensitive).
``iso_date``
    A valid calendar date in ``YYYY-MM-DD`` form.
``string``
    Anything else.

Column type
-----------
Within a column ``int`` widens to ``float`` when both appear.  The column's
*majority kind* is its most frequent non-null kind (ties go to the kind seen
first).  If every non-null cell has the majority kind the column takes that
type; otherwise it is ``string``, and each cell of another kind is a
``type_drift`` anomaly.  A column without non-null cells is ``string``.

``min``/``max`` are numbers for ``int``/``float``, booleans for ``bool`` and
strings for ``iso_date`` and ``string`` (lexicographic); they are ``None``
when the column has no non-null cells.

Anomalies
---------
``ragged_row``
    A data row whose cell count differs from the header's.
``duplicate_header``
    A header name (after stripping) used by more than one column.
``high_null``
    A column whose null rate is at least ``high_null_threshold``.
``type_drift``
    A cell whose kind differs from its column's majority kind.

Every anomaly carries the exact 1-based physical ``line`` where its record
starts (column-level anomalies use the header line).  Anomalies are sorted by
line, then column index, then kind; columns are reported in header order.
"""

import csv
import io
import re
from collections import Counter
from datetime import date

__all__ = ["DELIMITER_CANDIDATES", "NULL_TOKENS", "classify_value", "detect_delimiter", "profile_csv"]

DELIMITER_CANDIDATES = (",", ";", "\t", "|")
NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
_KIND_ORDER = {"duplicate_header": 0, "high_null": 1, "ragged_row": 2, "type_drift": 3}


def classify_value(value: str) -> str:
    """Return the kind of a single cell: null, int, float, bool, iso_date or string."""
    text = value.strip()
    if text.lower() in NULL_TOKENS:
        return "null"
    if _INT_RE.fullmatch(text):
        return "int"
    if _FLOAT_RE.fullmatch(text):
        return "float"
    if text.lower() in ("true", "false"):
        return "bool"
    if _DATE_RE.fullmatch(text):
        try:
            date.fromisoformat(text)
        except ValueError:
            return "string"
        return "iso_date"
    return "string"


def detect_delimiter(text: str) -> str:
    """Pick the candidate delimiter occurring most often in the first non-blank line.

    Ties are broken by the order of :data:`DELIMITER_CANDIDATES`; ``","`` is
    returned when no candidate occurs.
    """
    first = next((line for line in text.splitlines() if line.strip()), "")
    best = max(DELIMITER_CANDIDATES, key=lambda d: (first.count(d), -DELIMITER_CANDIDATES.index(d)))
    return best if first.count(best) else ","


def _convert(kind: str, text: str) -> object:
    if kind == "int":
        return int(text)
    if kind == "float":
        return float(text)
    if kind == "bool":
        return text.lower() == "true"
    return text


def _profile_column(index: int, name: str, cells: list[tuple[int, str]], row_count: int) -> tuple[dict, list[dict]]:
    """Profile one column given its ``(line, stripped_value)`` cells, nulls excluded."""
    kinds = [(line, text, classify_value(text)) for line, text in cells]
    raw_counts = Counter(kind for _, _, kind in kinds)
    widen = "int" in raw_counts and "float" in raw_counts
    merged = [(line, text, "float" if widen and kind == "int" else kind) for line, text, kind in kinds]

    counts = Counter(kind for _, _, kind in merged)
    first_seen = {}
    for position, (_, _, kind) in enumerate(merged):
        first_seen.setdefault(kind, position)
    majority = max(counts, key=lambda k: (counts[k], -first_seen[k])) if counts else None

    drift = []
    for line, text, kind in merged:
        if kind != majority:
            drift.append(
                {
                    "kind": "type_drift",
                    "line": line,
                    "column": name,
                    "column_index": index,
                    "expected": majority,
                    "found": kind,
                    "value": text,
                }
            )

    col_type = majority if majority is not None and not drift else "string"
    if col_type == "string":
        values = [text for _, text, _ in merged]
    else:
        values = [_convert(col_type, text) for _, text, _ in merged]

    null_count = row_count - len(cells)
    profile = {
        "index": index,
        "name": name,
        "type": col_type,
        "null_count": null_count,
        "null_rate": round(null_count / row_count, 6) if row_count else 0.0,
        "distinct_count": len({text for _, text in cells}),
        "min": min(values) if values else None,
        "max": max(values) if values else None,
        "type_counts": {kind: raw_counts[kind] for kind in sorted(raw_counts)},
    }
    return profile, drift


def profile_csv(text: str, *, delimiter: str | None = None, high_null_threshold: float = 0.5) -> dict:
    """Profile CSV ``text`` and return a deterministic, JSON-serializable report.

    ``delimiter`` defaults to :func:`detect_delimiter`.  The report holds
    ``dialect``, ``header_line`` (``None`` for empty input), ``row_count``,
    ``column_count``, ``columns`` in header order and sorted ``anomalies``.
    """
    if not 0.0 <= high_null_threshold <= 1.0:
        raise ValueError("high_null_threshold must be between 0 and 1")
    if delimiter is None:
        delimiter = detect_delimiter(text)

    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    records = []
    next_line = 1
    for row in reader:
        is_blank = len(row) <= 1 and not "".join(row).strip()
        if not is_blank:
            records.append((next_line, row))
        next_line = reader.line_num + 1

    report = {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header_line": None,
        "row_count": 0,
        "column_count": 0,
        "columns": [],
        "anomalies": [],
    }
    if not records:
        return report

    header_line, header = records[0]
    rows = records[1:]
    names = [name.strip() for name in header]
    anomalies = []

    positions = {}
    for index, name in enumerate(names):
        positions.setdefault(name, []).append(index)
    for name, indices in positions.items():
        if len(indices) > 1:
            anomalies.append(
                {
                    "kind": "duplicate_header",
                    "line": header_line,
                    "column": name,
                    "column_index": indices[0],
                    "column_indices": indices,
                }
            )

    cells = [[] for _ in names]
    for line, row in rows:
        if len(row) != len(names):
            anomalies.append(
                {"kind": "ragged_row", "line": line, "expected": len(names), "found": len(row)}
            )
        for index, value in enumerate(row[: len(names)]):
            stripped = value.strip()
            if stripped.lower() not in NULL_TOKENS:
                cells[index].append((line, stripped))

    columns = []
    for index, name in enumerate(names):
        profile, drift = _profile_column(index, name, cells[index], len(rows))
        columns.append(profile)
        anomalies.extend(drift)
        if rows and profile["null_rate"] >= high_null_threshold:
            anomalies.append(
                {
                    "kind": "high_null",
                    "line": header_line,
                    "column": name,
                    "column_index": index,
                    "null_rate": profile["null_rate"],
                }
            )

    anomalies.sort(key=lambda a: (a["line"], a.get("column_index", -1), _KIND_ORDER[a["kind"]]))
    report.update(
        header_line=header_line,
        row_count=len(rows),
        column_count=len(names),
        columns=columns,
        anomalies=anomalies,
    )
    return report
