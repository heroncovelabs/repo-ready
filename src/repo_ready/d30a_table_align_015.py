"""Render structured records as deterministic, aligned Markdown tables.

Pure standard library.  :func:`render_markdown_table` takes records as
mappings and a sequence of :class:`Column` descriptions and returns a
GitHub-flavoured Markdown table with:

- column alignment (``left``, ``right`` or ``center``), shown in the
  separator row and applied to every cell, header included;
- optional truncation: a value longer than ``Column.max_width`` is cut to
  that width and ends in ``...`` when there is room for it;
- escaping: backslashes and pipes are backslash-escaped, and line breaks or
  tabs become single spaces so every record stays on one table row.

Cell values must be ``str``, ``int``, ``float``, ``bool`` or ``None``
(``None`` renders as an empty cell, ``True``/``False`` as ``true``/``false``).
Rows keep their input order unless ``sort_by`` names a column, in which case
they are stably sorted by that column's formatted text.  The output is a pure
function of its inputs.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "ALIGNMENTS",
    "Column",
    "escape_cell",
    "format_cell",
    "render_markdown_table",
]

#: Supported column alignments.
ALIGNMENTS = ("left", "right", "center")

_ELLIPSIS = "..."
_MIN_WIDTH = 3


@dataclass(frozen=True)
class Column:
    """One table column.

    ``key`` names the record field, ``header`` is the title shown in the
    first row (defaults to ``key``), ``align`` is one of :data:`ALIGNMENTS`
    and ``max_width`` optionally caps the displayed length of the column's
    values and header (``None`` means no cap).
    """

    key: str
    header: str | None = None
    align: str = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str):
            raise TypeError("column key must be a string")
        if not self.key:
            raise ValueError("column key must not be empty")
        if self.header is not None:
            if not isinstance(self.header, str):
                raise TypeError("column header must be a string or None")
            if not self.header:
                raise ValueError("column header must not be empty")
        if not isinstance(self.align, str):
            raise TypeError("column align must be a string")
        if self.align not in ALIGNMENTS:
            raise ValueError(
                f"column align must be one of {', '.join(ALIGNMENTS)}; "
                f"got {self.align!r}"
            )
        if self.max_width is not None:
            if isinstance(self.max_width, bool) or not isinstance(self.max_width, int):
                raise TypeError("column max_width must be an int or None")
            if self.max_width < 1:
                raise ValueError("column max_width must be at least 1")

    @property
    def title(self) -> str:
        """The header text, falling back to :attr:`key`."""
        return self.key if self.header is None else self.header


def escape_cell(text: str) -> str:
    """Escape ``text`` for use inside a Markdown table cell.

    Backslashes become ``\\\\`` and pipes become ``\\|``; CRLF, CR, LF and
    tab characters become single spaces.
    """
    if not isinstance(text, str):
        raise TypeError("escape_cell expects a string")
    text = text.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    text = text.replace("\t", " ")
    return text.replace("\\", "\\\\").replace("|", "\\|")


def format_cell(value: object) -> str:
    """Return the plain (unescaped) text for a cell value.

    Raises :class:`TypeError` for values other than ``str``, ``int``,
    ``float``, ``bool`` or ``None``.
    """
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (str, int, float)):
        return str(value)
    raise TypeError(
        f"unsupported cell value type: {type(value).__name__}"
    )


def _truncate(text: str, max_width: int | None) -> str:
    if max_width is None or len(text) <= max_width:
        return text
    if max_width <= len(_ELLIPSIS):
        return text[:max_width]
    return text[: max_width - len(_ELLIPSIS)] + _ELLIPSIS


def _pad(text: str, width: int, align: str) -> str:
    if align == "right":
        return text.rjust(width)
    if align == "center":
        return text.center(width)
    return text.ljust(width)


def _separator(width: int, align: str) -> str:
    if align == "right":
        return "-" * (width - 1) + ":"
    if align == "center":
        return ":" + "-" * (width - 2) + ":"
    return ":" + "-" * (width - 1)


def _validate_columns(columns: Sequence[Column]) -> tuple[Column, ...]:
    if isinstance(columns, (str, bytes)) or not isinstance(columns, Sequence):
        raise TypeError("columns must be a sequence of Column objects")
    checked = tuple(columns)
    if not checked:
        raise ValueError("at least one column is required")
    for column in checked:
        if not isinstance(column, Column):
            raise TypeError("columns must contain only Column objects")
    titles = [column.title for column in checked]
    if len(set(titles)) != len(titles):
        raise ValueError("column titles must be unique")
    return checked


def render_markdown_table(
    records: Iterable[Mapping[str, object]],
    columns: Sequence[Column],
    *,
    sort_by: str | None = None,
) -> str:
    """Render ``records`` as an aligned Markdown table.

    Each record must be a mapping containing every ``Column.key``; a missing
    key raises :class:`ValueError`, a non-mapping record raises
    :class:`TypeError`.  ``sort_by`` must be one of the column keys or
    ``None``.  With no records the result is just the header and separator
    rows.  Lines are joined with ``"\\n"`` and carry no trailing newline.
    """
    checked = _validate_columns(columns)
    if sort_by is not None:
        if not isinstance(sort_by, str):
            raise TypeError("sort_by must be a string or None")
        keys = [column.key for column in checked]
        if sort_by not in keys:
            raise ValueError(f"sort_by {sort_by!r} is not a column key")
    sort_index = None if sort_by is None else [c.key for c in checked].index(sort_by)

    rows: list[list[str]] = []
    for position, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"record {position} must be a mapping")
        row: list[str] = []
        for column in checked:
            if column.key not in record:
                raise ValueError(
                    f"record {position} is missing column {column.key!r}"
                )
            row.append(format_cell(record[column.key]))
        rows.append(row)

    if sort_index is not None:
        rows.sort(key=lambda row: row[sort_index])

    header = [column.title for column in checked]
    body = [
        [
            escape_cell(_truncate(text, column.max_width))
            for text, column in zip(row, checked)
        ]
        for row in rows
    ]
    header_cells = [
        escape_cell(_truncate(title, column.max_width))
        for title, column in zip(header, checked)
    ]

    widths = [
        max(
            [_MIN_WIDTH, len(header_cells[i])]
            + [len(cells[i]) for cells in body]
        )
        for i in range(len(checked))
    ]

    def line(cells: Sequence[str]) -> str:
        padded = [
            _pad(cell, widths[i], checked[i].align) for i, cell in enumerate(cells)
        ]
        return "| " + " | ".join(padded) + " |"

    separator = [
        _separator(widths[i], column.align) for i, column in enumerate(checked)
    ]
    lines = [line(header_cells), "| " + " | ".join(separator) + " |"]
    lines.extend(line(cells) for cells in body)
    return "\n".join(lines)
