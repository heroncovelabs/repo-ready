"""Render structured records as deterministic ASCII or Markdown tables.

Pure standard library.  :func:`render_table` takes a sequence of mappings
(one per row) and returns a single string:

- ``style="ascii"``: box borders made of ``+``, ``-`` and ``|``;
- ``style="markdown"``: a GitHub-flavoured pipe table with alignment markers.

Columns are given as plain keys or as :class:`ColumnSpec` objects, which add a
header label, an alignment and a maximum cell width.  When no columns are
given they are the sorted union of the keys of all records.

Cell values may be ``str``, ``int``, ``bool``, finite ``float`` or ``None``
(rendered as an empty cell); anything else is rejected with ``TypeError``.
Every cell is sanitised so the output is pure ASCII on one line per row:
line breaks and other control characters become spaces and other non-ASCII
characters become ``?``.  Markdown cells also escape backslashes and pipes.
Cells wider than the column limit are truncated with ``...`` when the limit
allows room for it.

Rows keep their input order unless ``sort_by`` names a column, in which case
they are stably sorted by that column's sanitised text.  The output has no
trailing newline.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

__all__ = [
    "ALIGNMENTS",
    "STYLES",
    "ColumnSpec",
    "TableAlignError",
    "escape_cell",
    "render_table",
    "truncate_cell",
]

Alignment = Literal["left", "right", "center"]
Style = Literal["ascii", "markdown"]

#: Supported column alignments.
ALIGNMENTS: tuple[str, ...] = ("left", "right", "center")
#: Supported output styles.
STYLES: tuple[str, ...] = ("ascii", "markdown")

_ELLIPSIS = "..."
_MIN_MARKDOWN_WIDTH = 3


class TableAlignError(ValueError):
    """Raised for invalid table input (a ``ValueError`` subclass)."""


@dataclass(frozen=True)
class ColumnSpec:
    """One table column.

    ``key`` names the record field, ``header`` is the label (defaults to the
    key), ``align`` is one of :data:`ALIGNMENTS` and ``max_width`` optionally
    caps the column's cell width (an ``int`` of at least 1).
    """

    key: str
    header: str | None = None
    align: Alignment = "left"
    max_width: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str) or not self.key:
            raise TableAlignError("column key must be a non-empty str")
        if self.header is not None and not isinstance(self.header, str):
            raise TableAlignError(f"column {self.key!r}: header must be a str or None")
        if not isinstance(self.align, str) or self.align not in ALIGNMENTS:
            raise TableAlignError(
                f"column {self.key!r}: align must be one of {', '.join(ALIGNMENTS)}"
            )
        _check_width(self.max_width, f"column {self.key!r}: max_width")

    @property
    def label(self) -> str:
        return self.key if self.header is None else self.header


def _check_width(value: object, what: str) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, int):
        raise TableAlignError(f"{what} must be an int or None")
    if value < 1:
        raise TableAlignError(f"{what} must be an int of at least 1")


def _sanitize(text: str) -> str:
    """Make ``text`` one ASCII line: controls become spaces, others ``?``."""
    out = []
    for ch in text:
        code = ord(ch)
        if code < 32 or code == 127:
            out.append(" ")
        elif code < 127:
            out.append(ch)
        else:
            out.append("?")
    return "".join(out)


def escape_cell(value: object, style: str = "ascii") -> str:
    """Return ``value`` as sanitised cell text for ``style``.

    ``None`` becomes ``""``.  For ``"markdown"`` backslashes and pipes are
    escaped as ``\\\\`` and ``\\|``.
    """
    text = _cell_text(value)
    if style not in STYLES:
        raise TableAlignError(f"style must be one of {', '.join(STYLES)}")
    if style == "markdown":
        text = text.replace("\\", "\\\\").replace("|", "\\|")
    return text


def _cell_text(value: object) -> str:
    """Stringify one allowed cell value, then sanitise it."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return _sanitize(str(int(value)))
    if isinstance(value, float):
        if not math.isfinite(value):
            raise TableAlignError("float cell values must be finite")
        return _sanitize(repr(float(value)))
    if isinstance(value, str):
        return _sanitize(str.__str__(value))
    raise TypeError(
        f"unsupported cell value type {type(value).__name__}; "
        "expected str, int, bool, float or None"
    )


def truncate_cell(text: str, width: int) -> str:
    """Cut ``text`` to at most ``width`` characters.

    Text longer than ``width`` ends with ``...`` when ``width >= 4``; for
    smaller widths it is simply cut.  A trailing escape backslash left by the
    cut is dropped so that Markdown escapes stay intact.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    _check_width(width, "width")
    if len(text) <= width:
        return text
    keep = width - len(_ELLIPSIS) if width >= len(_ELLIPSIS) + 1 else width
    cut = text[:keep]
    # Drop a dangling escape: an odd run of backslashes at the cut point.
    run = len(cut) - len(cut.rstrip("\\"))
    if run % 2 == 1:
        cut = cut[:-1]
    if keep != width:
        cut += _ELLIPSIS
    return cut


def _normalise_columns(
    columns: Sequence[str | ColumnSpec] | None, records: list[Mapping[str, Any]]
) -> list[ColumnSpec]:
    if columns is None:
        if not records:
            raise TableAlignError("columns are required when there are no records")
        keys: set[str] = set()
        for record in records:
            keys.update(record.keys())
        return [ColumnSpec(key=k) for k in sorted(keys)]
    if isinstance(columns, (str, bytes, Mapping)) or not isinstance(columns, Iterable):
        raise TypeError("columns must be a sequence of str or ColumnSpec")
    specs: list[ColumnSpec] = []
    for item in columns:
        if isinstance(item, ColumnSpec):
            specs.append(item)
        elif isinstance(item, str):
            specs.append(ColumnSpec(key=item))
        else:
            raise TypeError("each column must be a str or ColumnSpec")
    if not specs:
        raise TableAlignError("columns must not be empty")
    seen: set[str] = set()
    for spec in specs:
        if spec.key in seen:
            raise TableAlignError(f"duplicate column key {spec.key!r}")
        seen.add(spec.key)
    return specs


def _normalise_records(records: object) -> list[Mapping[str, Any]]:
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise TypeError("records must be an iterable of mappings")
    rows: list[Mapping[str, Any]] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"record {index} must be a mapping")
        for key, value in record.items():
            if not isinstance(key, str):
                raise TableAlignError(f"record {index}: field names must be str")
            try:
                _cell_text(value)
            except TableAlignError as exc:
                raise TableAlignError(f"record {index}, field {key!r}: {exc}") from None
            except TypeError as exc:
                raise TypeError(f"record {index}, field {key!r}: {exc}") from None
        rows.append(record)
    return rows


def _pad(text: str, width: int, align: str) -> str:
    gap = width - len(text)
    if align == "right":
        return " " * gap + text
    if align == "center":
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text + " " * gap


def _rule(width: int, align: str, style: str) -> str:
    if style == "markdown":
        if align == "center":
            return ":" + "-" * (width - 2) + ":"
        if align == "right":
            return "-" * (width - 1) + ":"
        return ":" + "-" * (width - 1)
    return "-" * width


def render_table(
    records: Iterable[Mapping[str, Any]],
    columns: Sequence[str | ColumnSpec] | None = None,
    *,
    style: str = "ascii",
    max_width: int | None = None,
    sort_by: str | None = None,
) -> str:
    """Render ``records`` as a table and return it as one string.

    - ``columns``: keys or :class:`ColumnSpec` objects in display order; when
      ``None`` the sorted union of record keys is used (required when there
      are no records).  A record missing a column shows an empty cell.
    - ``style``: ``"ascii"`` or ``"markdown"``.
    - ``max_width``: default cell width cap for columns without their own.
    - ``sort_by``: a column key to stably sort rows by; ``None`` keeps input
      order.

    Raises :class:`TableAlignError` for invalid values and ``TypeError`` for
    wrongly typed arguments, records or cell values.
    """
    if not isinstance(style, str) or style not in STYLES:
        raise TableAlignError(f"style must be one of {', '.join(STYLES)}")
    _check_width(max_width, "max_width")
    if sort_by is not None and not isinstance(sort_by, str):
        raise TypeError("sort_by must be a str or None")

    rows = _normalise_records(records)
    specs = _normalise_columns(columns, rows)
    keys = [spec.key for spec in specs]
    if sort_by is not None and sort_by not in keys:
        raise TableAlignError(f"sort_by {sort_by!r} is not a column")

    # Sort on the sanitised, unescaped text; the stable sort keeps ties in order.
    order = list(range(len(rows)))
    if sort_by is not None:
        order.sort(key=lambda i: _cell_text(rows[i].get(sort_by)))
    cells = [
        [escape_cell(rows[i][k], style) if k in rows[i] else "" for k in keys]
        for i in order
    ]

    widths: list[int] = []
    for col, spec in enumerate(specs):
        limit = spec.max_width if spec.max_width is not None else max_width
        natural = max([len(spec.label)] + [len(r[col]) for r in cells])
        width = natural if limit is None else min(natural, limit)
        if style == "markdown":
            width = max(width, _MIN_MARKDOWN_WIDTH)
        widths.append(width)

    headers = [
        truncate_cell(escape_cell(spec.label, style), widths[i])
        for i, spec in enumerate(specs)
    ]
    body = [[truncate_cell(v, widths[i]) for i, v in enumerate(r)] for r in cells]
    aligns = [spec.align for spec in specs]

    def line(values: list[str]) -> str:
        parts = [_pad(v, widths[i], aligns[i]) for i, v in enumerate(values)]
        return "| " + " | ".join(parts) + " |"

    if style == "markdown":
        rule = "| " + " | ".join(
            _rule(widths[i], aligns[i], style) for i in range(len(specs))
        ) + " |"
        out = [line(headers), rule] + [line(r) for r in body]
    else:
        border = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
        out = [border, line(headers), border] + [line(r) for r in body]
        out.append(border)
    return "\n".join(out)
