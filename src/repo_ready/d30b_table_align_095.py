"""Format structured records as deterministic ASCII or Markdown tables.

Pure standard library (variant d30b-095, ``table_align``).

:func:`render_table` takes a sequence of mappings (records) and a sequence of
:class:`Column` specifications and returns the table as one string:

- ``fmt="ascii"``: a boxed table with ``+---+`` borders; every character of
  the output is printable ASCII.
- ``fmt="markdown"``: a GitHub-flavoured pipe table whose separator row carries
  the column alignment (``:---``, ``---:`` or ``:---:``).

Cell values may be ``str``, ``int``, ``float`` (finite), ``bool`` or ``None``
(rendered as an empty cell).  Control characters (including tabs and line
breaks) become spaces, non-ASCII characters become ``?`` in ASCII output, and
Markdown output escapes backslashes and pipes so a cell can never break the
row structure.  A column ``max_width`` truncates the *displayed* text, ending
with ``...`` when there is room for it.

Rows keep their input order unless ``sort_by`` names a column; then they are
sorted by that column's displayed text, with the input position as tie-breaker.
Invalid arguments raise :class:`TypeError` (wrong type) or :class:`ValueError`
(right type, wrong value).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "ALIGNMENTS",
    "ELLIPSIS",
    "FORMATS",
    "Column",
    "render_table",
    "truncate_text",
]

#: Supported column alignments.
ALIGNMENTS = ("left", "right", "center")

#: Supported output formats.
FORMATS = ("ascii", "markdown")

#: Suffix appended to truncated text when ``max_width`` leaves room for it.
ELLIPSIS = "..."

_MIN_MARKDOWN_WIDTH = 3


@dataclass(frozen=True)
class Column:
    """One table column.

    ``key`` names the record field; ``header`` is the title shown in the first
    row; ``align`` is one of :data:`ALIGNMENTS`; ``max_width`` optionally caps
    the displayed width of every cell in the column (``None`` means no cap).
    """

    key: str
    header: str
    align: str = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        _require_nonempty_str(self.key, "Column.key")
        _require_nonempty_str(self.header, "Column.header")
        if not isinstance(self.align, str):
            raise TypeError("Column.align must be a str")
        if self.align not in ALIGNMENTS:
            raise ValueError(f"Column.align must be one of {ALIGNMENTS}, got {self.align!r}")
        if self.max_width is not None:
            _require_positive_int(self.max_width, "Column.max_width")


def truncate_text(text: str, max_width: int) -> str:
    """Return ``text`` cut to at most ``max_width`` characters.

    Text longer than ``max_width`` ends with :data:`ELLIPSIS` when
    ``max_width`` is at least four; narrower limits cut without an ellipsis.
    Control characters are not normalised here; use :func:`render_table` for
    that.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    _require_positive_int(max_width, "max_width")
    if len(text) <= max_width:
        return text
    return _fit(list(text), max_width)


def render_table(
    records: Sequence[Mapping[str, object]],
    columns: Sequence[Column],
    *,
    fmt: str = "ascii",
    sort_by: str | None = None,
) -> str:
    """Render ``records`` as a table with the given ``columns``.

    ``records`` must be a list or tuple of mappings; each must contain every
    column key (extra keys are ignored).  ``columns`` must be a non-empty list
    or tuple of :class:`Column` with unique keys.  ``fmt`` is one of
    :data:`FORMATS`.  ``sort_by``, when given, must name one of the column keys.

    An empty ``records`` sequence renders the header only.  The result has no
    trailing newline.
    """
    if not isinstance(records, (list, tuple)):
        raise TypeError("records must be a list or tuple of mappings")
    if not isinstance(columns, (list, tuple)):
        raise TypeError("columns must be a list or tuple of Column")
    if not columns:
        raise ValueError("columns must not be empty")
    if not isinstance(fmt, str):
        raise TypeError("fmt must be a str")
    if fmt not in FORMATS:
        raise ValueError(f"fmt must be one of {FORMATS}, got {fmt!r}")
    for column in columns:
        if not isinstance(column, Column):
            raise TypeError("every column must be a Column")
    keys = [column.key for column in columns]
    if len(set(keys)) != len(keys):
        raise ValueError("column keys must be unique")
    if sort_by is not None:
        _require_nonempty_str(sort_by, "sort_by")
        if sort_by not in keys:
            raise ValueError(f"sort_by {sort_by!r} is not a column key")

    rows: list[list[list[str]]] = []  # per row, per cell: escaped pieces
    sort_texts: list[str] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"record {index} must be a mapping")
        cells: list[list[str]] = []
        for column in columns:
            if column.key not in record:
                raise ValueError(f"record {index} is missing key {column.key!r}")
            value = _normalise_value(record[column.key], index, column.key)
            if column.key == sort_by:
                sort_texts.append(value)
            cells.append(_cell_pieces(value, fmt))
        rows.append(cells)

    if sort_by is not None:
        order = sorted(range(len(rows)), key=lambda i: (sort_texts[i], i))
        rows = [rows[i] for i in order]

    # Truncate each cell to its column's max_width, then measure.
    fitted = [
        [_fit(pieces, column.max_width) for pieces, column in zip(row, columns)]
        for row in rows
    ]
    headers = [_fit(_cell_pieces(column.header, fmt), column.max_width) for column in columns]

    widths = [len(header) for header in headers]
    for row in fitted:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    if fmt == "markdown":
        widths = [max(width, _MIN_MARKDOWN_WIDTH) for width in widths]

    aligns = [column.align for column in columns]
    header_cells = [_pad(headers[i], widths[i], aligns[i]) for i in range(len(columns))]
    body = [
        [_pad(row[i], widths[i], aligns[i]) for i in range(len(columns))]
        for row in fitted
    ]

    if fmt == "ascii":
        return _ascii_table(header_cells, body, widths)
    return _markdown_table(header_cells, body, widths, aligns)


def _ascii_table(header: list[str], body: list[list[str]], widths: list[int]) -> str:
    border = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
    lines = [border, _ascii_row(header), border]
    lines.extend(_ascii_row(row) for row in body)
    lines.append(border)
    return "\n".join(lines)


def _ascii_row(cells: list[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def _markdown_table(
    header: list[str],
    body: list[list[str]],
    widths: list[int],
    aligns: list[str],
) -> str:
    separators = [_separator(widths[i], aligns[i]) for i in range(len(widths))]
    lines = [_markdown_row(header), _markdown_row(separators)]
    lines.extend(_markdown_row(row) for row in body)
    return "\n".join(lines)


def _markdown_row(cells: list[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def _separator(width: int, align: str) -> str:
    if align == "right":
        return "-" * (width - 1) + ":"
    if align == "center":
        return ":" + "-" * (width - 2) + ":"
    return ":" + "-" * (width - 1)


def _pad(text: str, width: int, align: str) -> str:
    gap = width - len(text)
    if align == "right":
        return " " * gap + text
    if align == "center":
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text + " " * gap


def _normalise_value(value: object, index: int, key: str) -> str:
    """Convert one record value to text, rejecting unsupported types."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        try:
            return str(value)
        except ValueError as exc:  # int exceeds the interpreter's digit limit
            raise ValueError(f"record {index} key {key!r} integer is too large") from exc
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError(f"record {index} key {key!r} must be a finite number")
        return str(value)
    raise TypeError(
        f"record {index} key {key!r} has unsupported type {type(value).__name__}"
    )


def _cell_pieces(text: str, fmt: str) -> list[str]:
    """Return one displayed piece per character, escaped for ``fmt``."""
    pieces: list[str] = []
    for ch in text:
        code = ord(ch)
        if code < 32 or code == 127:
            pieces.append(" ")
        elif fmt == "ascii":
            pieces.append(ch if code < 127 else "?")
        elif ch == "\\":
            pieces.append("\\\\")
        elif ch == "|":
            pieces.append("\\|")
        else:
            pieces.append(ch if code < 127 else "?")
    return pieces


def _fit(pieces: list[str], max_width: int | None) -> str:
    """Join ``pieces`` so the result is at most ``max_width`` characters wide.

    Pieces are never split, so an escape sequence is kept whole or dropped.
    """
    if max_width is None or sum(len(p) for p in pieces) <= max_width:
        return "".join(pieces)
    if max_width < len(ELLIPSIS) + 1:
        budget = max_width
        suffix = ""
    else:
        budget = max_width - len(ELLIPSIS)
        suffix = ELLIPSIS
    kept: list[str] = []
    used = 0
    for piece in pieces:
        if used + len(piece) > budget:
            break
        kept.append(piece)
        used += len(piece)
    return "".join(kept) + suffix


def _require_nonempty_str(value: object, name: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str")
    if not value:
        raise ValueError(f"{name} must not be empty")


def _require_positive_int(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    if value < 1:
        raise ValueError(f"{name} must be at least 1")
