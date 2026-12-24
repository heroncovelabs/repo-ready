"""Profile CSV text: dialect, per-column schema and data-quality anomalies.

The profiler reads CSV *text* with the standard :mod:`csv` module only.  The
first non-blank record is the header; blank lines are skipped.  When no
``delimiter`` is given, the candidate (``,``, ``;``, tab, ``|``) that splits
the header into the most fields wins, ties going to the earlier candidate.

Cell values are stripped of surrounding whitespace.  A cell is null when it is
empty or one of ``NA``, ``N/A``, ``NULL`` or ``None`` (case-insensitive), and
a short row's missing cells count as nulls.  Every other cell has one kind:

``bool``      ``true`` or ``false`` (case-insensitive)
``int``       optional sign followed by digits
``float``     decimal or exponent notation (``nan`` and ``inf`` are strings)
``iso_date``  a valid ``YYYY-MM-DD`` calendar date
``string``    anything else

A column's type is its most common kind (ties broken in the order above, with
``int`` before ``float``); when any ``float`` cell is present, ``int`` cells
count as ``float``.  A column with no non-null cells has type ``None``.
``min`` and ``max`` cover the cells matching the column type: numbers for
``int``/``float``, booleans for ``bool``, and strings otherwise.

Issues
------
``duplicate_header``
    A header name (after stripping) repeats an earlier one.
``ragged_row``
    A record's field count differs from the header's.
``type_drift``
    A non-null cell's kind does not match its column type.
``high_null``
    A column's null rate is at least ``null_threshold``.

Row-level issues carry the exact 1-based physical ``line`` on which the record
starts; ``high_null`` issues have ``line`` set to ``None``.  Columns are
reported by 1-based ``position`` in header order, and issues are sorted by
line, position and kind, so reports are deterministic and JSON-serializable.
"""

import csv
import io
import re
from datetime import date

__all__ = ["DELIMITER_CANDIDATES", "NULL_TOKENS", "TYPES", "profile_csv"]

DELIMITER_CANDIDATES = (",", ";", "\t", "|")
NULL_TOKENS = frozenset({"", "na", "n/a", "null", "none"})
TYPES = ("bool", "int", "float", "iso_date", "string")

_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _kind(value: str) -> str:
    """Return the kind of a non-null, stripped cell value."""
    if value.lower() in ("true", "false"):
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


def _convert(value: str, column_type: str):
    """Convert ``value`` to the comparable form used for ``min``/``max``."""
    if column_type == "int":
        return int(value)
    if column_type == "float":
        return float(value)
    if column_type == "bool":
        return value.lower() == "true"
    return value


def _matches(kind: str, column_type: str) -> bool:
    return kind == column_type or (kind == "int" and column_type == "float")


def _column_type(kind_counts: dict[str, int]) -> str | None:
    counts = dict(kind_counts)
    if "float" in counts:
        counts["float"] += counts.pop("int", 0)
    if not counts:
        return None
    return max(TYPES, key=lambda kind: (counts.get(kind, 0), -TYPES.index(kind)))


def _records(text: str, delimiter: str):
    """Yield ``(line, fields)`` for each non-blank record of ``text``."""
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    start = 1
    for fields in reader:
        if fields:
            yield start, fields
        start = reader.line_num + 1


def _sniff_delimiter(text: str) -> str:
    def header_width(candidate: str) -> int:
        first = next(_records(text, candidate), None)
        return len(first[1]) if first else 0

    return max(DELIMITER_CANDIDATES, key=lambda c: (header_width(c), -DELIMITER_CANDIDATES.index(c)))


def profile_csv(text: str, *, delimiter: str | None = None, null_threshold: float = 0.5) -> dict:
    """Profile CSV ``text`` and detect data-quality anomalies.

    Args:
        text: The CSV document as a string.
        delimiter: Field delimiter; sniffed from the header when ``None``.
        null_threshold: Null rate (between 0 and 1) at or above which a
            column is reported as ``high_null``.

    Returns:
        A dict with ``dialect`` (``delimiter`` and ``quotechar``),
        ``header_line`` (1-based, ``None`` for empty input), ``row_count``,
        ``columns`` (per-column profiles in header order) and ``issues``.
    """
    if not 0 <= null_threshold <= 1:
        raise ValueError(f"null_threshold must be between 0 and 1, got {null_threshold}")
    if delimiter is None:
        delimiter = _sniff_delimiter(text)

    report = {
        "dialect": {"delimiter": delimiter, "quotechar": '"'},
        "header_line": None,
        "row_count": 0,
        "columns": [],
        "issues": [],
    }
    records = _records(text, delimiter)
    header = next(records, None)
    if header is None:
        return report

    header_line, raw_names = header
    names = [name.strip() for name in raw_names]
    width = len(names)
    issues = []
    first_position: dict[str, int] = {}
    for position, name in enumerate(names, start=1):
        if name in first_position:
            issues.append({
                "kind": "duplicate_header",
                "line": header_line,
                "position": position,
                "name": name,
                "first_position": first_position[name],
            })
        else:
            first_position[name] = position

    cells: list[list[tuple[int, str]]] = [[] for _ in names]
    row_count = 0
    for line, fields in records:
        row_count += 1
        if len(fields) != width:
            issues.append({"kind": "ragged_row", "line": line, "expected": width, "actual": len(fields)})
        for index in range(width):
            cells[index].append((line, fields[index].strip() if index < len(fields) else ""))

    columns = []
    for position, (name, column_cells) in enumerate(zip(names, cells), start=1):
        values = [(line, value) for line, value in column_cells if value.lower() not in NULL_TOKENS]
        kinds = [_kind(value) for _, value in values]
        kind_counts: dict[str, int] = {}
        for kind in kinds:
            kind_counts[kind] = kind_counts.get(kind, 0) + 1
        column_type = _column_type(kind_counts)

        bounds = []
        for (line, value), kind in zip(values, kinds):
            if _matches(kind, column_type):
                bounds.append(_convert(value, column_type))
            else:
                issues.append({
                    "kind": "type_drift",
                    "line": line,
                    "position": position,
                    "name": name,
                    "expected": column_type,
                    "actual": kind,
                    "value": value,
                })

        null_count = row_count - len(values)
        null_rate = round(null_count / row_count, 6) if row_count else 0.0
        if row_count and null_rate >= null_threshold:
            issues.append({
                "kind": "high_null",
                "line": None,
                "position": position,
                "name": name,
                "null_rate": null_rate,
            })
        columns.append({
            "position": position,
            "name": name,
            "type": column_type,
            "null_count": null_count,
            "null_rate": null_rate,
            "distinct_count": len({value for _, value in values}),
            "min": min(bounds) if bounds else None,
            "max": max(bounds) if bounds else None,
        })

    issues.sort(key=lambda issue: (
        issue["line"] is None,
        issue["line"] or 0,
        issue.get("position", 0),
        issue["kind"],
    ))
    report.update(header_line=header_line, row_count=row_count, columns=columns, issues=issues)
    return report
