"""Format structured records as deterministic ASCII or Markdown tables.

Pure standard library (variant d30b-015, ``table_align``).

:func:`format_table` takes a sequence of :class:`ColumnSpec` (or plain header
strings) and a sequence of records.  A record is either a mapping keyed by the
column headers, or a sequence with exactly one value per column in column
order.  Every record must provide every column exactly once; unknown keys,
missing keys and wrong lengths are rejected.

Cell values may be ``str``, ``int``, finite ``float``, ``bool`` or ``None``
(rendered as an empty cell).  Anything else raises :class:`TypeError`.

Rendering rules:

- Whitespace control characters (tab, LF, CR, VT, FF) become a single space;
  other C0 control characters and DEL raise :class:`ValueError`.
- Backslash and pipe are escaped as ``\\\\`` and ``\\|`` in both styles, so
  the output stays parseable as a Markdown table.
- A column ``max_width`` truncates cells (and the header) to that many
  characters, ending with ``...`` when there is room; escape sequences are
  never split.
- Columns are padded to their widest visible cell and aligned as specified
  (``left``, ``right`` or ``center``).
- Rows keep input order unless ``sort_by`` names a column, in which case a
  stable sort on the rendered cell text is applied.
- ``style="ascii"`` draws ``+---+`` borders; ``style="markdown"`` draws a
  pipe table with an alignment separator row.

The result has no trailing newline.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "ALIGNMENTS",
    "STYLES",
    "ColumnSpec",
    "format_table",
]

ALIGNMENTS: tuple[str, ...] = ("left", "right", "center")
STYLES: tuple[str, ...] = ("ascii", "markdown")

_ELLIPSIS = "..."
_WHITESPACE_CONTROLS = frozenset("\t\n\r\x0b\x0c")
_ESCAPES = {"\\": "\\\\", "|": "\\|"}


@dataclass(frozen=True)
class ColumnSpec:
    """Specification of one table column.

    ``header`` must be a non-empty string.  ``align`` is one of
    :data:`ALIGNMENTS`.  ``max_width`` is ``None`` for no truncation or a
    positive ``int`` (not ``bool``) giving the maximum visible width.
    """

    header: str
    align: str = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.header, str):
            raise TypeError("ColumnSpec.header must be a str")
        if self.header == "":
            raise ValueError("ColumnSpec.header must not be empty")
        if not isinstance(self.align, str):
            raise TypeError("ColumnSpec.align must be a str")
        if self.align not in ALIGNMENTS:
            raise ValueError(f"ColumnSpec.align must be one of {ALIGNMENTS}")
        if self.max_width is not None:
            if isinstance(self.max_width, bool) or not isinstance(self.max_width, int):
                raise TypeError("ColumnSpec.max_width must be an int or None")
            if self.max_width < 1:
                raise ValueError("ColumnSpec.max_width must be at least 1")


def format_table(
    columns: Sequence[ColumnSpec | str],
    records: Iterable[Mapping[str, Any] | Sequence[Any]],
    *,
    style: str = "ascii",
    sort_by: str | None = None,
) -> str:
    """Render ``records`` as a table with the given ``columns``.

    Raises :class:`TypeError` for values of the wrong type and
    :class:`ValueError` for invalid values (no columns, duplicate headers,
    unknown ``style`` or ``sort_by``, malformed records, unsupported control
    characters, non-finite floats).
    """
    specs = _normalize_columns(columns)
    headers = [spec.header for spec in specs]
    header_rendered = [_sanitize(spec.header, "column header")[1] for spec in specs]

    if not isinstance(style, str):
        raise TypeError("style must be a str")
    if style not in STYLES:
        raise ValueError(f"style must be one of {STYLES}")
    if sort_by is not None:
        if not isinstance(sort_by, str):
            raise TypeError("sort_by must be a str or None")
        if sort_by not in headers:
            raise ValueError(f"sort_by {sort_by!r} is not a column header")

    if isinstance(records, (str, bytes, bytearray, Mapping)) or not isinstance(
        records, Iterable
    ):
        raise TypeError("records must be an iterable of records")

    rows: list[list[tuple[str, str]]] = []
    for index, record in enumerate(records):
        rows.append(_normalize_record(record, headers, index))

    if sort_by is not None:
        position = headers.index(sort_by)
        rows.sort(key=lambda row: row[position][0])

    return _render(specs, header_rendered, rows, style)


def _normalize_columns(columns: Any) -> list[ColumnSpec]:
    if isinstance(columns, (str, bytes, bytearray, Mapping)) or not isinstance(
        columns, Sequence
    ):
        raise TypeError("columns must be a sequence of ColumnSpec or str")
    if len(columns) == 0:
        raise ValueError("at least one column is required")

    specs: list[ColumnSpec] = []
    for column in columns:
        if isinstance(column, ColumnSpec):
            specs.append(column)
        elif isinstance(column, str):
            specs.append(ColumnSpec(header=column))
        else:
            raise TypeError("each column must be a ColumnSpec or str")

    seen: set[str] = set()
    for spec in specs:
        if spec.header in seen:
            raise ValueError(f"duplicate column header {spec.header!r}")
        seen.add(spec.header)
    return specs


def _normalize_record(
    record: Any, headers: list[str], index: int
) -> list[tuple[str, str]]:
    """Return one ``(raw_text, rendered_text)`` pair per column.

    ``rendered_text`` is the escaped, untruncated text; truncation happens in
    :func:`_render` because it needs the column width limit.
    """
    if isinstance(record, Mapping):
        for key in record:
            if not isinstance(key, str):
                raise TypeError(f"record {index}: keys must be str")
        unknown = [key for key in record if key not in headers]
        if unknown:
            raise ValueError(f"record {index}: unknown keys {sorted(unknown)!r}")
        missing = [header for header in headers if header not in record]
        if missing:
            raise ValueError(f"record {index}: missing keys {missing!r}")
        values = [record[header] for header in headers]
    elif isinstance(record, (list, tuple)):
        if len(record) != len(headers):
            raise ValueError(
                f"record {index}: expected {len(headers)} values, got {len(record)}"
            )
        values = list(record)
    else:
        raise TypeError(f"record {index} must be a mapping or a list/tuple")

    return [_cell_text(value, index) for value in values]


def _cell_text(value: Any, index: int) -> tuple[str, str]:
    """Return ``(collapsed_raw, rendered)`` for one cell value."""
    if value is None:
        raw = ""
    elif isinstance(value, bool):
        raw = "true" if value else "false"
    elif isinstance(value, int):
        raw = str(value)
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"record {index}: non-finite float is not allowed")
        raw = repr(value)
    elif isinstance(value, str):
        raw = value
    else:
        raise TypeError(
            f"record {index}: unsupported cell type {type(value).__name__}"
        )
    return _sanitize(raw, f"record {index}")


def _sanitize(raw: str, where: str) -> tuple[str, str]:
    """Collapse whitespace controls, reject other controls, escape markup."""
    cleaned: list[str] = []
    for char in raw:
        if char in _WHITESPACE_CONTROLS:
            cleaned.append(" ")
        elif ord(char) < 0x20 or ord(char) == 0x7F:
            raise ValueError(f"{where}: control character {ord(char):#04x}")
        else:
            cleaned.append(char)
    collapsed = "".join(cleaned)
    rendered = "".join(_ESCAPES.get(char, char) for char in collapsed)
    return collapsed, rendered


def _truncate(units: list[str], max_width: int | None) -> str:
    text = "".join(units)
    if max_width is None or len(text) <= max_width:
        return text
    budget = max_width - len(_ELLIPSIS) if max_width > len(_ELLIPSIS) else max_width
    kept: list[str] = []
    used = 0
    for unit in units:
        if used + len(unit) > budget:
            break
        kept.append(unit)
        used += len(unit)
    out = "".join(kept)
    if max_width > len(_ELLIPSIS):
        out += _ELLIPSIS
    return out


def _pad(text: str, width: int, align: str) -> str:
    gap = width - len(text)
    if align == "right":
        return " " * gap + text
    if align == "center":
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text + " " * gap


def _units(rendered: str) -> list[str]:
    """Split escaped text into units so truncation never splits an escape."""
    units: list[str] = []
    i = 0
    while i < len(rendered):
        step = 2 if rendered[i] == "\\" else 1
        units.append(rendered[i : i + step])
        i += step
    return units


def _separator(align: str, width: int) -> str:
    """Markdown alignment marker, at least three characters wide."""
    width = max(width, 3)
    if align == "right":
        return "-" * (width - 1) + ":"
    if align == "center":
        return ":" + "-" * (width - 2) + ":"
    if align == "left":
        return ":" + "-" * (width - 1)
    return "-" * width


def _render(
    specs: list[ColumnSpec],
    header_rendered: list[str],
    rows: list[list[tuple[str, str]]],
    style: str,
) -> str:
    header_cells = [
        _truncate(_units(text), spec.max_width) for spec, text in zip(specs, header_rendered)
    ]
    body = [
        [
            _truncate(_units(rendered), spec.max_width)
            for spec, (_, rendered) in zip(specs, row)
        ]
        for row in rows
    ]
    widths = [
        max([len(header_cells[c])] + [len(line[c]) for line in body])
        for c in range(len(specs))
    ]

    def line(cells: list[str]) -> str:
        padded = [_pad(cells[c], widths[c], specs[c].align) for c in range(len(specs))]
        return "| " + " | ".join(padded) + " |"

    if style == "markdown":
        separator = [_separator(spec.align, widths[c]) for c, spec in enumerate(specs)]
        lines = [line(header_cells), "| " + " | ".join(separator) + " |"]
        lines += [line(cells) for cells in body]
        return "\n".join(lines)

    border = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
    lines = [border, line(header_cells), border]
    lines += [line(cells) for cells in body]
    if body:
        lines.append(border)
    return "\n".join(lines)
