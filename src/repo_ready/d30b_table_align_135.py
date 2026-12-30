"""Render structured records as deterministic ASCII or Markdown tables.

Pure standard library (variant d30b-135, ``table_align``).

:func:`render_table` takes a sequence of records (mappings from column key to
cell value) and a sequence of :class:`Column` definitions and returns the table
as one string.  Behaviour:

- Cell values may be ``str``, ``int``, ``float`` (finite), ``bool`` or ``None``
  (rendered as an empty cell).  Anything else raises :class:`TypeError`.
- Every record must have exactly the keys named by the columns; missing or
  extra keys raise :class:`ValueError`.
- Control characters (including tabs and line breaks) are replaced by spaces.
  Markdown output also escapes backslashes and pipes.
- A column may cap its width with ``max_width``; longer text is cut and ends
  in ``...`` (or is simply cut when the cap is 3 or less).
- Columns are padded according to :data:`ALIGNMENTS` (``left``, ``right``,
  ``center``).
- Rows are kept in input order unless ``sort_by`` names a column; ties are
  broken by the full row text, so the output depends only on the input data.

The output has no trailing newline.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

__all__ = [
    "ALIGNMENTS",
    "STYLES",
    "Column",
    "escape_markdown_cell",
    "format_cell",
    "normalize_text",
    "render_table",
    "truncate_text",
]

#: Supported column alignments.
ALIGNMENTS = ("left", "right", "center")

#: Supported table styles.
STYLES = ("ascii", "markdown")

_ELLIPSIS = "..."
_MIN_MARKDOWN_WIDTH = 3


@dataclass(frozen=True)
class Column:
    """One table column.

    ``key`` names the record field, ``header`` is the title shown in the
    table, ``align`` is one of :data:`ALIGNMENTS` and ``max_width`` is an
    optional cap (a positive ``int``) on the cell text width.
    """

    key: str
    header: str
    align: str = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str):
            raise TypeError(f"Column.key must be str, not {type(self.key).__name__}")
        if not self.key:
            raise ValueError("Column.key must not be empty")
        if not isinstance(self.header, str):
            raise TypeError(
                f"Column.header must be str, not {type(self.header).__name__}"
            )
        if not self.header.strip():
            raise ValueError("Column.header must not be empty")
        if not isinstance(self.align, str):
            raise TypeError(f"Column.align must be str, not {type(self.align).__name__}")
        if self.align not in ALIGNMENTS:
            raise ValueError(
                f"Column.align must be one of {', '.join(ALIGNMENTS)}, not {self.align!r}"
            )
        if self.max_width is not None:
            if isinstance(self.max_width, bool) or not isinstance(self.max_width, int):
                raise TypeError(
                    "Column.max_width must be int or None, "
                    f"not {type(self.max_width).__name__}"
                )
            if self.max_width < 1:
                raise ValueError("Column.max_width must be at least 1")


def normalize_text(text: str) -> str:
    """Replace every control character (ordinal below 32, or 127) with a space."""
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")
    return "".join(
        " " if (ord(ch) < 32 or ord(ch) == 127) else ch for ch in text
    )


def truncate_text(text: str, width: int) -> str:
    """Cut ``text`` to at most ``width`` characters.

    Text that fits is returned unchanged.  Longer text keeps ``width - 3``
    characters and ends in ``...``; when ``width`` is 3 or less it is just cut.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")
    if isinstance(width, bool) or not isinstance(width, int):
        raise TypeError(f"width must be int, not {type(width).__name__}")
    if width < 1:
        raise ValueError("width must be at least 1")
    if len(text) <= width:
        return text
    if width <= len(_ELLIPSIS):
        return text[:width]
    return text[: width - len(_ELLIPSIS)] + _ELLIPSIS


def escape_markdown_cell(text: str) -> str:
    """Escape a cell for a Markdown table: backslashes, pipes, and controls."""
    normalized = normalize_text(text)
    return normalized.replace("\\", "\\\\").replace("|", "\\|")


def format_cell(value: object) -> str:
    """Convert one record value to its (unescaped, single-line) cell text."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return normalize_text(value)
    if isinstance(value, int):
        try:
            return str(value)
        except ValueError as exc:  # integer exceeds the interpreter's digit limit
            raise ValueError(f"integer cell value cannot be formatted: {exc}") from exc
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError("float cell values must be finite")
        return repr(value)
    raise TypeError(
        "cell values must be str, int, float, bool or None, "
        f"not {type(value).__name__}"
    )


def _validate_columns(columns: object) -> tuple[Column, ...]:
    if isinstance(columns, (str, bytes)) or not isinstance(columns, Sequence):
        raise TypeError("columns must be a sequence of Column")
    result = tuple(columns)
    if not result:
        raise ValueError("at least one column is required")
    seen: set[str] = set()
    for column in result:
        if not isinstance(column, Column):
            raise TypeError(
                f"columns must contain Column objects, not {type(column).__name__}"
            )
        if column.key in seen:
            raise ValueError(f"duplicate column key: {column.key!r}")
        seen.add(column.key)
    return result


def _validate_records(records: object, keys: frozenset[str]) -> list[Mapping[str, object]]:
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise TypeError("records must be a sequence of mappings")
    result: list[Mapping[str, object]] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(
                f"record {index} must be a mapping, not {type(record).__name__}"
            )
        for field in record:
            if not isinstance(field, str):
                raise TypeError(
                    f"record {index} has a non-str key: {type(field).__name__}"
                )
        present = set(record.keys())
        missing = sorted(keys - present)
        if missing:
            raise ValueError(f"record {index} is missing keys: {', '.join(missing)}")
        extra = sorted(present - keys)
        if extra:
            raise ValueError(f"record {index} has unknown keys: {', '.join(extra)}")
        result.append(record)
    return result


def _validate_style(style: object) -> str:
    if not isinstance(style, str):
        raise TypeError(f"style must be str, not {type(style).__name__}")
    if style not in STYLES:
        raise ValueError(f"style must be one of {', '.join(STYLES)}, not {style!r}")
    return style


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


def render_table(
    records: Sequence[Mapping[str, object]],
    columns: Sequence[Column],
    *,
    style: str = "ascii",
    sort_by: str | None = None,
) -> str:
    """Render ``records`` as a table with one row per record.

    ``style`` is ``"ascii"`` (bordered with ``+``, ``-`` and ``|``) or
    ``"markdown"`` (pipe table with alignment markers).  ``sort_by``, when
    given, must name one of the column keys; rows are then sorted by that
    cell's text and then by the whole row, so equal inputs always give equal
    output.  An empty ``records`` sequence gives a header-only table.
    """
    cols = _validate_columns(columns)
    style = _validate_style(style)
    if sort_by is not None:
        if not isinstance(sort_by, str):
            raise TypeError(f"sort_by must be str or None, not {type(sort_by).__name__}")
        if sort_by not in {c.key for c in cols}:
            raise ValueError(f"sort_by names an unknown column: {sort_by!r}")
    checked = _validate_records(records, frozenset(c.key for c in cols))

    rows: list[list[str]] = []
    for record in checked:
        row: list[str] = []
        for column in cols:
            text = format_cell(record[column.key])
            if column.max_width is not None:
                text = truncate_text(text, column.max_width)
            row.append(text)
        rows.append(row)

    if sort_by is not None:
        sort_index = next(i for i, c in enumerate(cols) if c.key == sort_by)
        rows.sort(key=lambda r: (r[sort_index], tuple(r)))

    headers = [normalize_text(c.header) for c in cols]
    if style == "markdown":
        escaped_rows = [[escape_markdown_cell(cell) for cell in row] for row in rows]
        escaped_headers = [escape_markdown_cell(h) for h in headers]
    else:
        escaped_rows = rows
        escaped_headers = headers

    min_width = _MIN_MARKDOWN_WIDTH if style == "markdown" else 1
    widths = []
    for i in range(len(cols)):
        width = max(
            [min_width, len(escaped_headers[i])]
            + [len(row[i]) for row in escaped_rows]
        )
        widths.append(width)

    if style == "markdown":
        return _render_markdown(cols, widths, escaped_headers, escaped_rows)
    return _render_ascii(cols, widths, escaped_headers, escaped_rows)


def _render_ascii(
    cols: tuple[Column, ...],
    widths: list[int],
    headers: list[str],
    rows: list[list[str]],
) -> str:
    border = "+" + "+".join("-" * (w + 2) for w in widths) + "+"

    def line(cells: list[str]) -> str:
        parts = [
            " " + _pad(cell, width, col.align) + " "
            for cell, width, col in zip(cells, widths, cols)
        ]
        return "|" + "|".join(parts) + "|"

    out = [border, line(headers), border]
    out.extend(line(row) for row in rows)
    out.append(border)
    return "\n".join(out)


def _render_markdown(
    cols: tuple[Column, ...],
    widths: list[int],
    headers: list[str],
    rows: list[list[str]],
) -> str:
    def line(cells: list[str]) -> str:
        parts = [
            " " + _pad(cell, width, col.align) + " "
            for cell, width, col in zip(cells, widths, cols)
        ]
        return "|" + "|".join(parts) + "|"

    rule = "|" + "|".join(
        _markdown_rule(width + 2, col.align) for width, col in zip(widths, cols)
    ) + "|"
    out = [line(headers), rule]
    out.extend(line(row) for row in rows)
    return "\n".join(out)
