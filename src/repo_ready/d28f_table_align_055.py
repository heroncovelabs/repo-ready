"""Format structured records into deterministic ASCII or Markdown tables.

Pure standard library.  :func:`format_table` takes an iterable of mappings
and a sequence of :class:`Column` specs (or plain key strings) and returns
the rendered table as text ending in a newline:

- ``style="markdown"``: a GitHub-flavoured Markdown table whose separator row
  encodes each column's alignment (``:---``, ``---:``, ``:---:``) and whose
  cells have ``|`` escaped as ``\\|``;
- ``style="ascii"``: a ``+---+`` bordered grid.

Cells are padded to the widest value of their column (measured with
:func:`len`), so both styles line up in a monospaced font.  Values may be
``str``, ``int``, ``float``, ``bool`` or ``None``; ``None`` and missing keys
render as ``placeholder``, booleans as ``true``/``false``.  Line breaks and
tabs inside a value are collapsed to single spaces.  A column's
``max_width`` truncates longer values with a trailing ``...``.

Rows keep their input order unless ``sort_by`` names columns to sort on;
sorting is stable, orders numbers numerically before text, and puts empty
values last, so the output depends only on the records' contents.

Invalid arguments raise :class:`TypeError` (wrong type) or
:class:`ValueError` (bad value) naming the offending column or record.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "ALIGNMENTS",
    "STYLES",
    "Column",
    "format_table",
    "truncate",
]

ALIGNMENTS = ("left", "right", "center")
STYLES = ("markdown", "ascii")

ELLIPSIS = "..."

_MARKDOWN_MIN_WIDTH = 3


@dataclass(frozen=True)
class Column:
    """One table column: record ``key``, display ``header`` and layout."""

    key: str
    header: str | None = None
    align: str = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str):
            raise TypeError(f"column key must be a string, got {self.key!r}")
        if not self.key:
            raise ValueError("column key must be a non-empty string")
        if self.header is not None and not isinstance(self.header, str):
            raise TypeError(f"column {self.key!r} header must be a string, got {self.header!r}")
        if self.align not in ALIGNMENTS:
            raise ValueError(f"column {self.key!r} align must be one of {ALIGNMENTS}, got {self.align!r}")
        if self.max_width is not None:
            if isinstance(self.max_width, bool) or not isinstance(self.max_width, int):
                raise TypeError(f"column {self.key!r} max_width must be an int, got {self.max_width!r}")
            if self.max_width < 1:
                raise ValueError(f"column {self.key!r} max_width must be at least 1, got {self.max_width}")

    @property
    def title(self) -> str:
        """The header text, defaulting to the key."""
        return self.key if self.header is None else self.header


def truncate(text: str, max_width: int | None) -> str:
    """Shorten ``text`` to ``max_width`` characters, ending in ``...`` when cut.

    Widths of three or less cannot fit the ellipsis, so the text is cut hard.
    """
    if max_width is None or len(text) <= max_width:
        return text
    if max_width <= len(ELLIPSIS):
        return text[:max_width]
    return text[: max_width - len(ELLIPSIS)] + ELLIPSIS


def _normalize_columns(columns: Sequence[Column | str]) -> list[Column]:
    if isinstance(columns, str) or not isinstance(columns, Sequence):
        raise TypeError(f"columns must be a sequence of Column or str, got {columns!r}")
    normalized = []
    for column in columns:
        if isinstance(column, str):
            column = Column(column)
        elif not isinstance(column, Column):
            raise TypeError(f"column must be a Column or str, got {column!r}")
        normalized.append(column)
    if not normalized:
        raise ValueError("at least one column is required")
    keys = [c.key for c in normalized]
    duplicates = sorted({k for k in keys if keys.count(k) > 1})
    if duplicates:
        raise ValueError(f"duplicate column keys: {duplicates}")
    return normalized


def _check_value(value: object, key: str, index: int) -> object:
    if value is not None and not isinstance(value, (str, int, float)):
        raise TypeError(
            f"record {index} column {key!r} has unsupported value type "
            f"{type(value).__name__}: {value!r}"
        )
    return value


def _text(value: object, placeholder: str) -> str:
    if value is None:
        return placeholder
    if isinstance(value, bool):
        return "true" if value else "false"
    return " ".join(str(value).split()) if isinstance(value, str) else str(value)


def _sort_key(value: object) -> tuple[int, float, str]:
    if value is None or value == "":
        return (2, 0.0, "")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return (0, float(value), "")
    return (1, 0.0, _text(value, ""))


def _escape(text: str, style: str) -> str:
    return text.replace("|", "\\|") if style == "markdown" else text


def _pad(text: str, width: int, align: str) -> str:
    gap = width - len(text)
    if align == "right":
        return " " * gap + text
    if align == "center":
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text + " " * gap


def _markdown_rule(width: int, align: str) -> str:
    if align == "right":
        return "-" * (width - 1) + ":"
    if align == "center":
        return ":" + "-" * (width - 2) + ":"
    return ":" + "-" * (width - 1)


def format_table(
    records: Iterable[Mapping[str, object]],
    columns: Sequence[Column | str],
    *,
    style: str = "markdown",
    sort_by: Sequence[str] = (),
    placeholder: str = "",
) -> str:
    """Render ``records`` as a table with one row per record.

    Raises :class:`TypeError` when ``columns``, a record or a value has the
    wrong type, and :class:`ValueError` for an unknown ``style``, duplicate or
    empty columns, or a ``sort_by`` key that is not a column.
    """
    if style not in STYLES:
        raise ValueError(f"style must be one of {STYLES}, got {style!r}")
    if not isinstance(placeholder, str):
        raise TypeError(f"placeholder must be a string, got {placeholder!r}")
    cols = _normalize_columns(columns)
    if isinstance(sort_by, str) or not isinstance(sort_by, Sequence):
        raise TypeError(f"sort_by must be a sequence of column keys, got {sort_by!r}")
    keys = {c.key for c in cols}
    unknown = [k for k in sort_by if k not in keys]
    if unknown:
        raise ValueError(f"sort_by keys are not columns: {unknown}")

    rows: list[list[object]] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"record {index} must be a mapping, got {type(record).__name__}")
        rows.append([_check_value(record.get(c.key), c.key, index) for c in cols])

    positions = [next(i for i, c in enumerate(cols) if c.key == k) for k in sort_by]
    if positions:
        rows.sort(key=lambda row: [_sort_key(row[i]) for i in positions])

    header = [_escape(truncate(_text(c.title, ""), c.max_width), style) for c in cols]
    body = [
        [_escape(truncate(_text(v, placeholder), c.max_width), style) for v, c in zip(row, cols)]
        for row in rows
    ]
    min_width = _MARKDOWN_MIN_WIDTH if style == "markdown" else 1
    widths = [max([min_width, len(header[i])] + [len(row[i]) for row in body]) for i in range(len(cols))]

    def line(cells: list[str]) -> str:
        padded = (_pad(cell, w, c.align) for cell, w, c in zip(cells, widths, cols))
        return "| " + " | ".join(padded) + " |"

    if style == "markdown":
        rule = "| " + " | ".join(_markdown_rule(w, c.align) for w, c in zip(widths, cols)) + " |"
        lines = [line(header), rule, *(line(row) for row in body)]
    else:
        border = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
        lines = [border, line(header), border, *(line(row) for row in body), border]
    return "\n".join(lines) + "\n"
