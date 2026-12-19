"""Render a compact terminal readiness summary card with copy-paste fixes.

Each check is a :class:`CardCheck` (or a mapping with the same keys) holding a
``name``, a ``status`` of ``pass``, ``warn`` or ``fail`` (case-insensitive), an
optional one-line ``detail`` and an optional ``remediation`` shell command::

    {"name": "lockfile", "status": "warn", "remediation": "pip freeze > requirements.lock"}

:func:`render_summary_card` draws a boxed card with one ``[PASS]``/``[WARN]``/
``[FAIL]`` badge row per check followed by the remediation commands of every
warn/fail check (failures first, duplicates dropped).  The commands are printed
below the box, without borders or color codes, so they can be copied straight
into a shell.

ANSI color is opt-in (``color=True``) and only ever wraps badge text, so the
visible layout is identical with and without it.  :func:`should_use_color`
applies the ``NO_COLOR``/``FORCE_COLOR`` conventions.  Control characters in
names and details are replaced by spaces so untrusted text cannot inject escape
sequences; a remediation command containing control characters (including
newlines) is rejected because pasting it would run more than one line.  Only
the standard library is used and output is deterministic.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, TextIO

__all__ = [
    "ANSI_COLORS",
    "ANSI_RESET",
    "DEFAULT_TITLE",
    "DEFAULT_WIDTH",
    "MIN_WIDTH",
    "STATUSES",
    "CardCheck",
    "badge",
    "overall_status",
    "remediation_commands",
    "render_summary_card",
    "should_use_color",
]

STATUSES = ("pass", "warn", "fail")
DEFAULT_TITLE = "Repo readiness"
DEFAULT_WIDTH = 72
MIN_WIDTH = 40
ANSI_RESET = "\x1b[0m"
ANSI_COLORS = {"pass": "\x1b[1;32m", "warn": "\x1b[1;33m", "fail": "\x1b[1;31m"}

_SEVERITY = {"fail": 0, "warn": 1, "pass": 2}
_BADGE_WIDTH = len("[PASS]")
_ELLIPSIS = "..."


@dataclass(frozen=True)
class CardCheck:
    """One readiness check shown as a row on the card."""

    name: str
    status: str
    detail: str = ""
    remediation: str = ""

    def __post_init__(self) -> None:
        for field in ("name", "status", "detail", "remediation"):
            if not isinstance(getattr(self, field), str):
                raise TypeError(f"{field} must be a string")
        status = self.status.strip().lower()
        if status not in STATUSES:
            raise ValueError(f"status must be one of {', '.join(STATUSES)}")
        name = _clean(self.name)
        if not name:
            raise ValueError("name must be non-empty")
        remediation = self.remediation.strip()
        if any(_is_control(char) for char in remediation):
            raise ValueError("remediation must be a single line without control characters")
        object.__setattr__(self, "status", status)
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "detail", _clean(self.detail))
        object.__setattr__(self, "remediation", remediation)

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> CardCheck:
        """Build a check from a mapping; missing optional keys default to ``""``."""
        if not isinstance(data, Mapping):
            raise TypeError("check must be a mapping or CardCheck")
        return cls(
            name=data.get("name", ""),
            status=data.get("status", ""),
            detail=data.get("detail", ""),
            remediation=data.get("remediation", ""),
        )


def badge(status: str, *, color: bool = False) -> str:
    """Return the ``[PASS]``/``[WARN]``/``[FAIL]`` badge, ANSI-colored if requested."""
    key = status.strip().lower() if isinstance(status, str) else status
    if key not in STATUSES:
        raise ValueError(f"status must be one of {', '.join(STATUSES)}")
    text = f"[{key.upper()}]"
    return f"{ANSI_COLORS[key]}{text}{ANSI_RESET}" if color else text


def overall_status(checks: Iterable[CardCheck]) -> str:
    """Return the worst status in ``checks``; ``warn`` when there are none.

    An empty run is not evidence of readiness, so it never reports ``pass``.
    """
    statuses = [check.status for check in checks]
    if not statuses:
        return "warn"
    return min(statuses, key=_SEVERITY.__getitem__)


def remediation_commands(checks: Iterable[CardCheck]) -> list[str]:
    """Return remediation commands of failing then warning checks, deduplicated.

    Input order is kept within each status; passing checks contribute nothing.
    """
    ordered = sorted(
        (check for check in checks if check.status != "pass" and check.remediation),
        key=lambda check: _SEVERITY[check.status],
    )
    return list(dict.fromkeys(check.remediation for check in ordered))


def render_summary_card(
    checks: Sequence[CardCheck | Mapping[str, Any]],
    *,
    title: str = DEFAULT_TITLE,
    color: bool = False,
    width: int = DEFAULT_WIDTH,
) -> str:
    """Return the summary card for ``checks`` as newline-terminated text.

    ``width`` is the visible width of the box in characters (at least
    :data:`MIN_WIDTH`); long names and details are truncated with ``...``.

    Raises ``TypeError`` for a non-sequence ``checks`` or malformed entries and
    ``ValueError`` for invalid check values or ``width``.
    """
    if isinstance(checks, (str, bytes)) or not isinstance(checks, Sequence):
        raise TypeError("checks must be a sequence of CardCheck or mappings")
    if isinstance(width, bool) or not isinstance(width, int) or width < MIN_WIDTH:
        raise ValueError(f"width must be an integer of at least {MIN_WIDTH}")
    if not isinstance(title, str):
        raise TypeError("title must be a string")

    parsed = [check if isinstance(check, CardCheck) else CardCheck.from_mapping(check) for check in checks]
    inner = width - 4
    status = overall_status(parsed)
    passing = sum(check.status == "pass" for check in parsed)
    summary = f"{passing}/{len(parsed)} passing"

    rule = "+" + "-" * (width - 2) + "+"
    header_room = inner - _BADGE_WIDTH - len(summary) - 2
    header_title = _truncate(_clean(title) or DEFAULT_TITLE, header_room)
    gap = " " * (inner - len(header_title) - _BADGE_WIDTH - len(summary) - 1)
    lines = [
        rule,
        f"| {header_title}{gap}{badge(status, color=color)} {summary} |",
        rule,
    ]

    if not parsed:
        lines.append(_row("No checks were run.", inner))
    name_width = min(max((len(check.name) for check in parsed), default=0), inner // 3)
    for check in parsed:
        name = _truncate(check.name, name_width).ljust(name_width)
        text = name
        if check.detail:
            text = f"{name}  {check.detail}"
        text = _truncate(text, inner - _BADGE_WIDTH - 1)
        padding = " " * (inner - _BADGE_WIDTH - 1 - len(text))
        lines.append(f"| {badge(check.status, color=color)} {text}{padding} |")
    lines.append(rule)

    commands = remediation_commands(parsed)
    if commands:
        lines.append("")
        lines.append("Remediation (copy-paste):")
        lines.extend(f"  {command}" for command in commands)
    return "\n".join(lines) + "\n"


def should_use_color(stream: TextIO, env: Mapping[str, str]) -> bool:
    """Decide whether to color output written to ``stream``.

    A non-empty ``NO_COLOR`` disables color, otherwise a non-empty
    ``FORCE_COLOR`` enables it; failing both, color is used only for a TTY.
    """
    if env.get("NO_COLOR"):
        return False
    if env.get("FORCE_COLOR"):
        return True
    isatty = getattr(stream, "isatty", None)
    return bool(isatty and isatty())


def _row(text: str, inner: int) -> str:
    return f"| {_truncate(text, inner).ljust(inner)} |"


def _is_control(char: str) -> bool:
    return unicodedata.category(char).startswith("C")


def _clean(text: str) -> str:
    return "".join(" " if _is_control(char) else char for char in text).strip()


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    if limit <= len(_ELLIPSIS):
        return text[:limit]
    return text[: limit - len(_ELLIPSIS)] + _ELLIPSIS
