"""Render structured records as deterministic ASCII or Markdown tables.

Pure standard library (variant d29a-035).  The public API is:

- :class:`Column`: one output column; ``key`` selects the record field,
  ``header`` is the title (defaults to ``key``), ``align`` is ``"left"``,
  ``"right"`` or ``"center"``, and ``max_width`` optionally truncates cells.
- :func:`format_cell`: convert one value to display text.
- :func:`render_table`: render records as an ``"ascii"`` or ``"markdown"``
  table.

Rules:

- Records are mappings.  A missing key renders as an empty cell.  ``None``
  renders as an empty cell.  Only ``str``, ``int``, ``float`` and ``bool``
  values are accepted; anything else raises :class:`TypeError`.
- Rows keep their input order unless ``sort_by`` names column keys, in which
  case rows are stably sorted by the display text of those columns.
- Truncation cuts the raw text to ``max_width`` characters, ending with
  ``"..."`` when there is room for it, and only then applies escaping.
- Markdown escapes backslash and ``|``.  Line breaks and tabs become spaces
  in both formats.  ASCII output replaces non-ASCII characters with ``"?"``.
- Output has no trailing newline.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

__all__ = [
    "ALIGNMENTS",
    "FORMATS",
    "Column",
    "format_cell",
    "render_table",
]

Align = Literal["left", "right", "center"]

ALIGNMENTS: tuple[str, ...] = ("left", "right", "center")
FORMATS: tuple[str, ...] = ("ascii", "markdown")

_ELLIPSIS = "..."
_CONTROL_TO_SPACE = str.maketrans({"\r": " ", "\n": " ", "\t": " ", "\v": " ", "\f": " "})


def _check_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    return value


@dataclass(frozen=True)
class Column:
    """One table column.

    ``key`` is the record field to read.  ``header`` defaults to ``key``.
    ``max_width`` is either ``None`` (no truncation) or a positive int.
    """

    key: str
    header: str | None = None
    align: Align = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str):
            raise TypeError(f"Column.key must be a str, got {type(self.key).__name__}")
        if not self.key:
            raise ValueError("Column.key must be a non-empty string")
        if self.header is not None and not isinstance(self.header, str):
            raise TypeError(
                f"Column.header must be a str or None, got {type(self.header).__name__}"
            )
        if not isinstance(self.align, str) or self.align not in ALIGNMENTS:
            raise ValueError(f"Column.align must be one of {ALIGNMENTS}, got {self.align!r}")
        if self.max_width is not None:
            width = _check_int(self.max_width, "Column.max_width")
            if width < 1:
                raise ValueError(f"Column.max_width must be >= 1, got {width}")

    @property
    def title(self) -> str:
        return self.key if self.header is None else self.header


def _raw_text(value: object) -> str:
    """Return the display text of a value before escaping or truncation."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return value.translate(_CONTROL_TO_SPACE)
    if isinstance(value, int):
        try:
            return str(value)
        except ValueError as exc:  # int exceeds the interpreter's digit limit
            raise ValueError(f"integer value is too large to format: {exc}") from exc
    if isinstance(value, float):
        return repr(value)
    raise TypeError(
        "cell values must be str, int, float, bool or None, "
        f"got {type(value).__name__}"
    )


def _truncate(text: str, max_width: int | None) -> str:
    if max_width is None or len(text) <= max_width:
        return text
    if max_width > len(_ELLIPSIS):
        return text[: max_width - len(_ELLIPSIS)] + _ELLIPSIS
    return text[:max_width]


def _escape(text: str, fmt: str) -> str:
    if fmt == "markdown":
        return text.replace("\\", "\\\\").replace("|", "\\|")
    return "".join(ch if ord(ch) < 128 else "?" for ch in text)


def format_cell(value: object, *, max_width: int | None = None, fmt: str = "markdown") -> str:
    """Return the display text of ``value``.

    The text is truncated to ``max_width`` (``None`` for no limit), then
    escaped for ``fmt`` (``"ascii"`` or ``"markdown"``).
    """
    if max_width is not None:
        max_width = _check_int(max_width, "max_width")
        if max_width < 1:
            raise ValueError(f"max_width must be >= 1, got {max_width}")
    if not isinstance(fmt, str) or fmt not in FORMATS:
        raise ValueError(f"fmt must be one of {FORMATS}, got {fmt!r}")
    return _escape(_truncate(_raw_text(value), max_width), fmt)


def _validate_columns(columns: object) -> tuple[Column, ...]:
    if isinstance(columns, (str, bytes)) or not isinstance(columns, Iterable):
        raise TypeError("columns must be a sequence of Column")
    cols = tuple(columns)
    if not cols:
        raise ValueError("at least one column is required")
    seen: set[str] = set()
    for col in cols:
        if not isinstance(col, Column):
            raise TypeError(f"columns must contain Column objects, got {type(col).__name__}")
        if col.key in seen:
            raise ValueError(f"duplicate column key: {col.key!r}")
        seen.add(col.key)
    return cols


def _validate_records(records: object) -> list[Mapping[str, object]]:
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise TypeError("records must be an iterable of mappings")
    rows: list[Mapping[str, object]] = []
    for rec in records:
        if not isinstance(rec, Mapping):
            raise TypeError(f"each record must be a mapping, got {type(rec).__name__}")
        rows.append(rec)
    return rows


def _pad(text: str, width: int, align: str) -> str:
    if align == "right":
        return text.rjust(width)
    if align == "center":
        return text.center(width)
    return text.ljust(width)


def render_table(
    records: Iterable[Mapping[str, object]],
    columns: Sequence[Column],
    *,
    fmt: str = "markdown",
    sort_by: Sequence[str] | None = None,
) -> str:
    """Render ``records`` as a table with the given ``columns``.

    ``fmt`` is ``"markdown"`` or ``"ascii"``.  ``sort_by`` optionally lists
    column keys to sort rows by (stable, ascending, on display text).
    Raises :class:`TypeError` or :class:`ValueError` on invalid arguments.
    """
    if not isinstance(fmt, str) or fmt not in FORMATS:
        raise ValueError(f"fmt must be one of {FORMATS}, got {fmt!r}")
    cols = _validate_columns(columns)
    rows = _validate_records(records)

    keys = {c.key for c in cols}
    if sort_by is not None:
        if isinstance(sort_by, (str, bytes)) or not isinstance(sort_by, Iterable):
            raise TypeError("sort_by must be a sequence of column keys")
        sort_keys = tuple(sort_by)
        for k in sort_keys:
            if not isinstance(k, str):
                raise TypeError(f"sort_by entries must be str, got {type(k).__name__}")
            if k not in keys:
                raise ValueError(f"sort_by key {k!r} is not a column key")
    else:
        sort_keys = ()

    body: list[list[str]] = []
    for rec in rows:
        # Validate every value of every record, including fields no column
        # shows, so bad input is never silently accepted.
        for value in rec.values():
            _raw_text(value)
        # Use the untruncated text so sort order does not depend on width.
        body.append([_raw_text(rec.get(col.key)) for col in cols])

    if sort_keys:
        index = {c.key: i for i, c in enumerate(cols)}
        order = sorted(
            range(len(rows)),
            key=lambda r: tuple(body[r][index[k]] for k in sort_keys),
        )
        body = [body[r] for r in order]

    # Truncate and escape after sorting.  Escaping is applied to the raw text
    # so the sort order is by the readable value.
    header = [_escape(_truncate(c.title, c.max_width), fmt) for c in cols]
    table = [
        [_escape(_truncate(raw, c.max_width), fmt) for raw, c in zip(cells, cols)]
        for cells in body
    ]

    if fmt == "markdown":
        return _render_markdown(header, table, cols)
    return _render_ascii(header, table, cols)


def _render_markdown(header: list[str], table: list[list[str]], cols: tuple[Column, ...]) -> str:
    widths = [
        max([len(header[i])] + [len(row[i]) for row in table]) for i in range(len(cols))
    ]
    widths = [max(w, 3) for w in widths]

    def line(cells: list[str]) -> str:
        return "| " + " | ".join(
            _pad(cell, widths[i], cols[i].align) for i, cell in enumerate(cells)
        ) + " |"

    sep_cells = []
    for i, col in enumerate(cols):
        w = widths[i]
        if col.align == "left":
            sep_cells.append(":" + "-" * (w - 1))
        elif col.align == "right":
            sep_cells.append("-" * (w - 1) + ":")
        else:
            sep_cells.append(":" + "-" * (w - 2) + ":")
    sep = "| " + " | ".join(sep_cells) + " |"

    lines = [line(header), sep] + [line(row) for row in table]
    return "\n".join(lines)


def _render_ascii(header: list[str], table: list[list[str]], cols: tuple[Column, ...]) -> str:
    widths = [
        max([len(header[i])] + [len(row[i]) for row in table]) for i in range(len(cols))
    ]
    border = "+" + "+".join("-" * (w + 2) for w in widths) + "+"

    def line(cells: list[str]) -> str:
        return "| " + " | ".join(
            _pad(cell, widths[i], cols[i].align) for i, cell in enumerate(cells)
        ) + " |"

    lines = [border, line(header), border] + [line(row) for row in table]
    if table:
        lines.append(border)
    return "\n".join(lines)
