"""Deterministic ASCII and Markdown table rendering for structured records.

``render_table`` turns a sequence of mapping records into a table.  Each
:class:`Column` names the record key it reads, its header title, its alignment
and an optional ``max_width`` that truncates long cells with ``...``.

Output is fully determined by the input:

* rows keep their input order, or are sorted by the rendered text of one
  column (``sort_by``) with a stable sort, so ties keep input order;
* widths come from the rendered text, never from the terminal;
* control characters are replaced by spaces, and in ``"ascii"`` mode every
  non-ASCII character is replaced by ``?``;
* in ``"markdown"`` mode ``\\`` and ``|`` are backslash-escaped so they cannot
  break the table.

Invalid arguments raise ``TypeError`` (wrong type) or ``ValueError`` (wrong
value, including records with missing or unknown keys).  Only the standard
library is used.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, Optional, Union

__all__ = [
    "ALIGNMENTS",
    "FORMATS",
    "Alignment",
    "CellValue",
    "Column",
    "Format",
    "ELLIPSIS",
    "format_cell",
    "render_table",
]

Alignment = Literal["left", "right", "center"]
Format = Literal["ascii", "markdown"]
CellValue = Union[str, int, float, bool, None]

ALIGNMENTS: tuple[str, ...] = ("left", "right", "center")
FORMATS: tuple[str, ...] = ("ascii", "markdown")
ELLIPSIS = "..."

_MIN_MD_WIDTH = 3  # markdown delimiter rows need at least three characters


@dataclass(frozen=True)
class Column:
    """One table column.

    ``key`` is the record key read for this column, ``title`` the header text.
    ``max_width`` (``None`` for unlimited) truncates rendered cells longer than
    that many characters; the cut is marked with ``...`` when there is room.
    """

    key: str
    title: str
    align: Alignment = "left"
    max_width: Optional[int] = None

    def __post_init__(self) -> None:
        if not isinstance(self.key, str):
            raise TypeError("Column.key must be str")
        if not self.key:
            raise ValueError("Column.key must not be empty")
        if not isinstance(self.title, str):
            raise TypeError("Column.title must be str")
        if not isinstance(self.align, str):
            raise TypeError("Column.align must be str")
        if self.align not in ALIGNMENTS:
            raise ValueError(f"Column.align must be one of {ALIGNMENTS}")
        if self.max_width is not None:
            if isinstance(self.max_width, bool) or not isinstance(self.max_width, int):
                raise TypeError("Column.max_width must be int or None")
            if self.max_width < 1:
                raise ValueError("Column.max_width must be at least 1")


def _check_format(fmt: object) -> None:
    if not isinstance(fmt, str):
        raise TypeError("format must be str")
    if fmt not in FORMATS:
        raise ValueError(f"format must be one of {FORMATS}")


def _validate_columns(columns: object) -> tuple[Column, ...]:
    if not isinstance(columns, (list, tuple)):
        raise TypeError("columns must be a list or tuple of Column")
    if not columns:
        raise ValueError("at least one column is required")
    seen: set[str] = set()
    for column in columns:
        if not isinstance(column, Column):
            raise TypeError("every entry of columns must be a Column")
        if column.key in seen:
            raise ValueError(f"duplicate column key: {column.key!r}")
        seen.add(column.key)
    return tuple(columns)


def _check_value(value: object, key: str) -> None:
    if value is None or isinstance(value, (str, bool)):
        return
    if isinstance(value, int):
        return
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError(f"field {key!r} holds a non-finite float")
        return
    raise TypeError(f"field {key!r} holds unsupported type {type(value).__name__}")


def _raw_text(value: CellValue) -> str:
    """Plain text of a validated cell value, before escaping."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        try:
            return str(value)
        except ValueError as exc:  # int exceeds the interpreter's digit limit
            raise ValueError("integer field is too large to format") from exc
    if isinstance(value, float):
        return repr(value)
    return value


def _truncate(text: str, max_width: Optional[int]) -> str:
    if max_width is None or len(text) <= max_width:
        return text
    if max_width <= len(ELLIPSIS):
        return text[:max_width]
    return text[: max_width - len(ELLIPSIS)] + ELLIPSIS


def _escape(text: str, fmt: str) -> str:
    out = []
    for ch in text:
        code = ord(ch)
        if code < 32 or code == 127:
            out.append(" ")
        elif fmt == "ascii" and code > 126:
            out.append("?")
        elif fmt == "markdown" and ch in ("\\", "|"):
            out.append("\\" + ch)
        else:
            out.append(ch)
    return "".join(out)


def format_cell(value: CellValue, *, max_width: Optional[int] = None, fmt: Format = "ascii") -> str:
    """Render one cell value to escaped, truncated text.

    Accepts ``None`` (rendered empty), ``bool`` (``true``/``false``), ``int``,
    finite ``float`` and ``str``.  Anything else raises ``TypeError``.
    """
    _check_value(value, "cell")
    _check_format(fmt)
    if max_width is not None:
        if isinstance(max_width, bool) or not isinstance(max_width, int):
            raise TypeError("max_width must be int or None")
        if max_width < 1:
            raise ValueError("max_width must be at least 1")
    return _escape(_truncate(_raw_text(value), max_width), fmt)


def _pad(text: str, width: int, align: str) -> str:
    gap = width - len(text)
    if align == "right":
        return " " * gap + text
    if align == "center":
        left = gap // 2
        return " " * left + text + " " * (gap - left)
    return text + " " * gap


def _border(widths: Sequence[int]) -> str:
    return "+" + "+".join("-" * (w + 2) for w in widths) + "+"


def _line(cells: Sequence[str], widths: Sequence[int], aligns: Sequence[str]) -> str:
    parts = [" " + _pad(c, w, a) + " " for c, w, a in zip(cells, widths, aligns)]
    return "|" + "|".join(parts) + "|"


def _delimiter(align: str, width: int) -> str:
    if align == "center":
        return ":" + "-" * (width - 2) + ":"
    if align == "right":
        return "-" * (width - 1) + ":"
    return ":" + "-" * (width - 1)


def render_table(
    columns: Sequence[Column],
    records: Sequence[Mapping[str, CellValue]],
    *,
    fmt: Format = "ascii",
    sort_by: Optional[str] = None,
) -> str:
    """Render ``records`` as a table with one row per record.

    Every record must have exactly the keys named by ``columns``; a missing or
    unknown key raises ``ValueError``.  ``sort_by`` names a column key whose
    rendered text orders the rows (stable, so ties keep input order).  The
    result has no trailing newline.
    """
    cols = _validate_columns(columns)
    _check_format(fmt)
    if not isinstance(records, (list, tuple)):
        raise TypeError("records must be a list or tuple of mappings")
    if sort_by is not None:
        if not isinstance(sort_by, str):
            raise TypeError("sort_by must be str or None")
        if sort_by not in {c.key for c in cols}:
            raise ValueError(f"sort_by {sort_by!r} is not a column key")

    keys = [c.key for c in cols]
    key_set = set(keys)
    rows: list[list[str]] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise TypeError(f"record {index} must be a mapping")
        for k in record:
            if not isinstance(k, str):
                raise TypeError(f"record {index} has a non-str key")
        missing = [k for k in keys if k not in record]
        if missing:
            raise ValueError(f"record {index} is missing keys: {missing}")
        unknown = sorted(k for k in record if k not in key_set)
        if unknown:
            raise ValueError(f"record {index} has unknown keys: {unknown}")
        for k in keys:
            _check_value(record[k], k)
        rows.append([
            _escape(_truncate(_raw_text(record[c.key]), c.max_width), fmt)
            for c in cols
        ])

    if sort_by is not None:
        idx = keys.index(sort_by)
        rows.sort(key=lambda r: r[idx])  # list.sort is stable

    headers = [
        _escape(_truncate(c.title, c.max_width), fmt) for c in cols
    ]
    widths = [
        max([len(headers[i])] + [len(r[i]) for r in rows]) for i in range(len(cols))
    ]
    aligns = [c.align for c in cols]

    if fmt == "markdown":
        widths = [max(w, _MIN_MD_WIDTH) for w in widths]
        lines = [_line(headers, widths, aligns)]
        lines.append(
            "|" + "|".join(" " + _delimiter(a, w) + " " for a, w in zip(aligns, widths)) + "|"
        )
        lines.extend(_line(r, widths, aligns) for r in rows)
        return "\n".join(lines)

    border = _border(widths)
    lines = [border, _line(headers, widths, aligns), border]
    lines.extend(_line(r, widths, aligns) for r in rows)
    lines.append(border)
    return "\n".join(lines)
