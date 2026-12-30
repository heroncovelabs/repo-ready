"""Format structured records into deterministic ASCII or Markdown tables.

Pure standard library.  :func:`render_table` takes records as mappings and a
sequence of :class:`Column` definitions (or plain column keys) and returns a
table as a string:

- ``style="ascii"``: a boxed table bordered with ``+``, ``-`` and ``|``;
- ``style="markdown"``: a GitHub-flavoured Markdown pipe table.

Each column has an alignment (``left``, ``right`` or ``center``) and an
optional ``max_width``.  Cells longer than ``max_width`` are truncated with
``...`` (or cut without it when ``max_width`` is 3 or less).  Newlines, carriage
returns and tabs inside cells are escaped as ``\\n``, ``\\r`` and ``\\t`` so
every row stays on one line; in Markdown output ``|`` is escaped as ``\\|``.

``None`` cells render as empty strings.  Records are rendered in input order
unless ``sort_by`` names a column, in which case the sort is stable on the
textual value of that column.  The same input always produces the same output.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "ALIGNMENTS",
    "ELLIPSIS",
    "STYLES",
    "Column",
    "escape_cell",
    "render_table",
    "truncate_text",
]

ALIGNMENTS = ("left", "right", "center")
STYLES = ("ascii", "markdown")
ELLIPSIS = "..."

_MIN_MARKDOWN_WIDTH = 3
_CONTROL_ESCAPES = {"\n": "\\n", "\r": "\\r", "\t": "\\t"}


@dataclass(frozen=True)
class Column:
    """A table column: the record ``key`` it shows, its title and layout.

    ``title`` defaults to ``key``.  ``max_width`` of ``None`` means unlimited.
    """

    key: str
    title: str | None = None
    align: str = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key:
            raise ValueError("column key must be a non-empty string")
        if self.title is not None and not isinstance(self.title, str):
            raise TypeError("column title must be a string or None")
        if self.align not in ALIGNMENTS:
            raise ValueError(f"align must be one of {ALIGNMENTS}, got {self.align!r}")
        if self.max_width is not None:
            if isinstance(self.max_width, bool) or not isinstance(self.max_width, int):
                raise TypeError("max_width must be an int or None")
            if self.max_width < 1:
                raise ValueError("max_width must be at least 1")

    @property
    def header(self) -> str:
        """The text shown in the header row."""
        return self.key if self.title is None else self.title


def truncate_text(text: str, width: int | None) -> str:
    """Cut ``text`` to at most ``width`` characters, adding ``...`` if it fits."""
    if width is None or len(text) <= width:
        return text
    if width <= len(ELLIPSIS):
        return text[:width]
    return text[: width - len(ELLIPSIS)] + ELLIPSIS


def escape_cell(value: object, style: str = "ascii") -> str:
    """Return the display text of one cell, with control characters escaped."""
    if style not in STYLES:
        raise ValueError(f"style must be one of {STYLES}, got {style!r}")
    text = "" if value is None else str(value)
    if style == "markdown":
        text = text.replace("|", "\\|")
    for char, escaped in _CONTROL_ESCAPES.items():
        text = text.replace(char, escaped)
    return text


def _pad(text: str, width: int, align: str) -> str:
    if align == "right":
        return text.rjust(width)
    if align == "center":
        return text.center(width)
    return text.ljust(width)


def _separator(align: str, width: int) -> str:
    dashes = "-" * width
    if align == "right":
        return dashes[:-1] + ":"
    if align == "center":
        return ":" + dashes[1:-1] + ":"
    return ":" + dashes[1:]


def _normalise_columns(columns: Sequence[Column | str]) -> tuple[Column, ...]:
    if isinstance(columns, (str, bytes)) or not isinstance(columns, Sequence):
        raise TypeError("columns must be a sequence of Column or str")
    result: list[Column] = []
    for item in columns:
        if isinstance(item, str):
            item = Column(item)
        elif not isinstance(item, Column):
            raise TypeError("columns must contain Column or str items")
        result.append(item)
    if not result:
        raise ValueError("at least one column is required")
    keys = [column.key for column in result]
    duplicates = sorted({key for key in keys if keys.count(key) > 1})
    if duplicates:
        raise ValueError(f"duplicate column keys: {duplicates}")
    return tuple(result)


def _normalise_records(
    records: Iterable[Mapping[str, object]], columns: tuple[Column, ...]
) -> list[Mapping[str, object]]:
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise TypeError("records must be an iterable of mappings")
    rows: list[Mapping[str, object]] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"record {index} is not a mapping")
        for column in columns:
            if column.key not in record:
                raise ValueError(f"record {index} is missing column {column.key!r}")
        rows.append(record)
    return rows


def render_table(
    records: Iterable[Mapping[str, object]],
    columns: Sequence[Column | str],
    *,
    style: str = "ascii",
    sort_by: str | None = None,
) -> str:
    """Render ``records`` as a table with the given ``columns``.

    Returns the table without a trailing newline.  Raises ``TypeError`` or
    ``ValueError`` for malformed columns, records, style or ``sort_by``.
    """
    if style not in STYLES:
        raise ValueError(f"style must be one of {STYLES}, got {style!r}")
    cols = _normalise_columns(columns)
    rows = _normalise_records(records, cols)

    if sort_by is not None:
        if sort_by not in {column.key for column in cols}:
            raise ValueError(f"sort_by {sort_by!r} is not a column key")
        rows = sorted(rows, key=lambda record: "" if record[sort_by] is None else str(record[sort_by]))

    headers = [escape_cell(column.header, style) for column in cols]
    cells = [
        [escape_cell(record[column.key], style) for column in cols] for record in rows
    ]

    widths: list[int] = []
    for position, column in enumerate(cols):
        header = truncate_text(headers[position], column.max_width)
        width = len(header)
        for row in cells:
            width = max(width, len(truncate_text(row[position], column.max_width)))
        if style == "markdown":
            width = max(width, _MIN_MARKDOWN_WIDTH)
        widths.append(width)

    def fmt_row(values: list[str]) -> list[str]:
        return [
            _pad(truncate_text(value, column.max_width), width, column.align)
            for value, column, width in zip(values, cols, widths)
        ]

    if style == "markdown":
        lines = ["| " + " | ".join(fmt_row(headers)) + " |"]
        lines.append(
            "| "
            + " | ".join(_separator(column.align, width) for column, width in zip(cols, widths))
            + " |"
        )
        for row in cells:
            lines.append("| " + " | ".join(fmt_row(row)) + " |")
        return "\n".join(lines)

    border = "+" + "+".join("-" * (width + 2) for width in widths) + "+"
    lines = [border, "| " + " | ".join(fmt_row(headers)) + " |", border]
    for row in cells:
        lines.append("| " + " | ".join(fmt_row(row)) + " |")
    lines.append(border)
    return "\n".join(lines)
