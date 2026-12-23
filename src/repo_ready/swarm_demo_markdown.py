"""Render swarm demo step results as a GitHub-flavored Markdown status table."""

from __future__ import annotations

_COLUMNS = ("Step", "Status", "Cost", "Wall (s)")


def render_status_table(rows: list[dict[str, str]]) -> str:
    """Return ``rows`` as a Markdown table sorted by ``Step``.

    Each row is read by the column names ``Step``, ``Status``, ``Cost`` and
    ``Wall (s)``; a missing key renders as an empty cell and other keys are
    ignored.  Rows sharing a ``Step`` are ordered by the remaining columns, so
    the output never depends on input order.  An empty ``rows`` yields only the
    header and separator lines.  The result ends with a newline.
    """
    records = sorted(tuple(row.get(column, "") for column in _COLUMNS) for row in rows)
    lines = [_line(_COLUMNS), _line(("---",) * len(_COLUMNS))]
    lines.extend(_line(tuple(_cell(value) for value in record)) for record in records)
    return "\n".join(lines) + "\n"


def _line(cells: tuple[str, ...]) -> str:
    return "| " + " | ".join(cells) + " |"


def _cell(text: str) -> str:
    """Escape backslashes and pipes and keep the cell on one line."""
    single_line = " ".join(text.splitlines())
    return single_line.replace("\\", "\\\\").replace("|", "\\|")
