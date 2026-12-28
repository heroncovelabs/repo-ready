"""Format structured records as deterministic ASCII or Markdown tables.

Pure standard library.  :func:`format_table` takes an iterable of mapping
records and a sequence of :class:`Column` specifications and returns a
string.  Records are rendered in the order given (no sorting), so output is
deterministic for identical input.

Each column names a record key and may declare:

- ``align``: ``"left"`` (default), ``"right"`` or ``"center"``;
- ``max_width``: maximum cell width in characters, or ``None`` for no limit.
  Longer cells are truncated; when there is room (``max_width > 3``) the
  cut text ends with ``"..."``, otherwise it is simply cut.

Cell values are converted with :func:`str` after validation: ``None``
becomes an empty cell, ``bool``, ``int``, ``float`` and ``str`` are accepted;
anything else raises :class:`TypeError`.  Cell text is escaped: ``|`` becomes
``\\|`` and line breaks become single spaces, so every record stays on one
table row.

Two styles are supported: ``"markdown"`` (pipe table with alignment markers)
and ``"ascii"`` (``+---+`` bordered grid).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

__all__ = [
    "ALIGNMENTS",
    "STYLES",
    "Column",
    "escape_cell",
    "format_table",
    "truncate_cell",
]

Alignment = Literal["left", "right", "center"]
Style = Literal["markdown", "ascii"]

#: Accepted column alignments.
ALIGNMENTS = ("left", "right", "center")
#: Accepted table styles.
STYLES = ("markdown", "ascii")

ELLIPSIS = "..."
_CELL_TYPES = (str, int, float, bool)


@dataclass(frozen=True)
class Column:
    """Specification of one table column.

    ``key`` is the record key, ``title`` the header text (defaults to
    ``key``), ``align`` the cell alignment and ``max_width`` the optional
    truncation width.
    """

    key: str
    title: str | None = None
    align: Alignment = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key.strip():
            raise ValueError(f"column key must be a non-empty string, got {self.key!r}")
        if self.title is not None and not isinstance(self.title, str):
            raise ValueError(f"column title must be a string or None, got {self.title!r}")
        if self.align not in ALIGNMENTS:
            raise ValueError(f"column align must be one of {ALIGNMENTS}, got {self.align!r}")
        if self.max_width is not None:
            if isinstance(self.max_width, bool) or not isinstance(self.max_width, int):
                raise ValueError(f"column max_width must be an int or None, got {self.max_width!r}")
            if self.max_width < 1:
                raise ValueError(f"column max_width must be at least 1, got {self.max_width}")

    @property
    def header(self) -> str:
        """The header text: ``title`` when given, otherwise ``key``."""
        return self.key if self.title is None else self.title


def escape_cell(text: str) -> str:
    """Escape ``|`` as ``\\|`` and replace CR/LF with single spaces."""
    return text.replace("\r\n", " ").replace("\r", " ").replace("\n", " ").replace("|", "\\|")


def truncate_cell(text: str, max_width: int | None) -> str:
    """Return ``text`` cut to at most ``max_width`` characters.

    ``None`` means no limit.  Text longer than ``max_width`` ends with
    ``"..."`` when ``max_width`` is greater than 3, otherwise it is cut
    without an ellipsis.  Raises :class:`ValueError` for ``max_width < 1``.
    """
    if max_width is None:
        return text
    if isinstance(max_width, bool) or not isinstance(max_width, int) or max_width < 1:
        raise ValueError(f"max_width must be a positive int or None, got {max_width!r}")
    if len(text) <= max_width:
        return text
    if max_width <= len(ELLIPSIS):
        return text[:max_width]
    return text[: max_width - len(ELLIPSIS)] + ELLIPSIS


def _render_cell(text: str, max_width: int | None) -> str:
    """Escape ``text``, then truncate it without splitting an escaped pipe."""
    escaped = escape_cell(text)
    if max_width is None or len(escaped) <= max_width:
        return escaped
    keep = max_width if max_width <= len(ELLIPSIS) else max_width - len(ELLIPSIS)
    body = escaped[:keep]
    if body.endswith("\\") and escaped[keep : keep + 1] == "|":
        body = body[:-1]
    return body if max_width <= len(ELLIPSIS) else body + ELLIPSIS


def _cell_text(value: object, key: str) -> str:
    if value is None:
        return ""
    if not isinstance(value, _CELL_TYPES):
        raise TypeError(f"value for {key!r} must be str, int, float, bool or None, got {type(value).__name__}")
    return str(value)


def _pad(text: str, width: int, align: Alignment) -> str:
    if align == "right":
        return text.rjust(width)
    if align == "center":
        return text.center(width)
    return text.ljust(width)


def _validate_columns(columns: Sequence[Column]) -> tuple[Column, ...]:
    cols = tuple(columns)
    if not cols:
        raise ValueError("at least one column is required")
    for col in cols:
        if not isinstance(col, Column):
            raise TypeError(f"columns must be Column instances, got {type(col).__name__}")
    keys = [c.key for c in cols]
    if len(set(keys)) != len(keys):
        raise ValueError(f"duplicate column keys: {keys}")
    return cols


def format_table(
    records: Iterable[Mapping[str, object]],
    columns: Sequence[Column],
    *,
    style: Style = "markdown",
) -> str:
    """Render ``records`` as a table with one row per record, in given order.

    Each record is a mapping; missing keys render as empty cells.  Raises
    :class:`ValueError` for empty or invalid columns, an unknown ``style``,
    or a record that is not a mapping, and :class:`TypeError` for values of
    unsupported types.  The result ends with a newline.
    """
    if style not in STYLES:
        raise ValueError(f"style must be one of {STYLES}, got {style!r}")
    cols = _validate_columns(columns)

    rows: list[list[str]] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise ValueError(f"record {index} must be a mapping, got {type(record).__name__}")
        row = []
        for col in cols:
            text = _cell_text(record.get(col.key), col.key)
            row.append(_render_cell(text, col.max_width))
        rows.append(row)

    headers = [escape_cell(c.header) for c in cols]
    widths = [
        max([len(headers[i])] + [len(r[i]) for r in rows]) for i in range(len(cols))
    ]
    if style == "markdown":
        return _markdown(cols, headers, rows, widths)
    return _ascii(cols, headers, rows, widths)


def _markdown(
    cols: Sequence[Column], headers: list[str], rows: list[list[str]], widths: list[int]
) -> str:
    def line(cells: list[str]) -> str:
        padded = [_pad(c, w, "left") for c, w in zip(cells, widths)]
        return "| " + " | ".join(padded) + " |"

    def divider(col: Column, width: int) -> str:
        # Markdown alignment markers need at least three dashes per column.
        dashes = "-" * max(width, 3)
        if col.align == "right":
            return dashes[:-1] + ":"
        if col.align == "center":
            return ":" + dashes[1:-1] + ":"
        return dashes

    out = [line(headers)]
    out.append("| " + " | ".join(divider(c, w) for c, w in zip(cols, widths)) + " |")
    for row in rows:
        out.append("| " + " | ".join(_pad(c, w, col.align) for c, col, w in zip(row, cols, widths)) + " |")
    return "\n".join(out) + "\n"


def _ascii(
    cols: Sequence[Column], headers: list[str], rows: list[list[str]], widths: list[int]
) -> str:
    border = "+" + "+".join("-" * (w + 2) for w in widths) + "+"

    def line(cells: list[str], aligns: list[str]) -> str:
        parts = [" " + _pad(c, w, a) + " " for c, w, a in zip(cells, widths, aligns)]
        return "|" + "|".join(parts) + "|"

    out = [border, line(headers, ["left"] * len(cols)), border]
    aligns = [c.align for c in cols]
    for row in rows:
        out.append(line(row, aligns))
    if rows:
        out.append(border)
    return "\n".join(out) + "\n"
