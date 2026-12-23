"""Extract declared Makefile targets and their prerequisites from source text.

``extract_makefile_targets(text)`` reads the text of a Makefile and returns one
:class:`MakefileTarget` per declared target name, in file order.  Only rule
header lines are used:

- comments (``# ...`` to end of line; a backslash-escaped ``\\#`` is literal)
  are removed;
- backslash-newline continuations are joined into one logical line;
- recipe lines (logical lines starting with a tab) are skipped;
- variable assignments (``FOO = x``, ``FOO := x``, ``FOO ::= x``, ``FOO ?= x``,
  ``FOO += x``, ``FOO != x``) and target-specific variable assignments
  (``target: FOO = x``) are skipped;
- directives such as ``include``, ``define`` and ``ifeq`` are skipped.

A rule header ``a b: c d | e`` yields one target per name (``a`` and ``b``),
each with prerequisites ``("c", "d")`` and order-only prerequisites ``("e",)``.
Text after ``;`` on a rule line is a recipe and is ignored.  Names are returned
verbatim, so variable references and pattern rules such as ``%.o`` are kept.

Errors
------
``TypeError`` when ``text`` is not a ``str``.  Empty text yields ``[]``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "MakefileTarget",
    "extract_makefile_targets",
    "extractMakefileTargets",
]

_ASSIGNMENT = re.compile(r"^[^:=]*?(?::{1,3}=|\?=|\+=|!=|=)")
_DIRECTIVES = frozenset(
    {
        "include",
        "-include",
        "sinclude",
        "define",
        "endef",
        "export",
        "unexport",
        "override",
        "undefine",
        "vpath",
        "ifeq",
        "ifneq",
        "ifdef",
        "ifndef",
        "else",
        "endif",
    }
)


@dataclass(frozen=True)
class MakefileTarget:
    """A declared target: its name, prerequisites and 1-based source line."""

    name: str
    prerequisites: tuple[str, ...]
    order_only: tuple[str, ...]
    line: int

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready view of the target."""
        return {
            "name": self.name,
            "prerequisites": list(self.prerequisites),
            "order_only": list(self.order_only),
            "line": self.line,
        }


def extract_makefile_targets(text: str) -> list[MakefileTarget]:
    """Return the targets declared in the Makefile source ``text``.

    Raises ``TypeError`` when ``text`` is not a string.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}")
    targets: list[MakefileTarget] = []
    for line_number, logical in _logical_lines(text):
        if logical.startswith("\t"):
            continue
        content = _strip_comment(logical).strip()
        if not content or _is_skipped(content):
            continue
        targets.extend(_parse_rule(content, line_number))
    return targets


#: camelCase spelling of :func:`extract_makefile_targets`.
extractMakefileTargets = extract_makefile_targets


def _logical_lines(text: str) -> list[tuple[int, str]]:
    """Join backslash continuations; return ``(first_line_number, text)`` pairs."""
    lines: list[tuple[int, str]] = []
    pieces: list[str] = []
    start = 0
    for number, raw in enumerate(text.splitlines(), start=1):
        if not pieces:
            start = number
        if raw.endswith("\\"):
            pieces.append(raw[:-1])
            continue
        pieces.append(raw)
        lines.append((start, " ".join(pieces)))
        pieces = []
    if pieces:
        lines.append((start, " ".join(pieces)))
    return lines


def _strip_comment(line: str) -> str:
    """Remove a ``#`` comment; a backslash-escaped ``#`` is kept."""
    for index, char in enumerate(line):
        if char == "#" and (index == 0 or line[index - 1] != "\\"):
            return line[:index]
    return line


def _is_skipped(content: str) -> bool:
    """``True`` for variable assignments and directives."""
    if _ASSIGNMENT.match(content):
        return True
    first = content.split(None, 1)[0]
    return first in _DIRECTIVES


def _parse_rule(content: str, line_number: int) -> list[MakefileTarget]:
    """Return the targets of a rule header, or ``[]`` when there is none."""
    colon = content.find(":")
    if colon == -1:
        return []
    head = content[:colon]
    rest_start = colon + 2 if content.startswith("::", colon) else colon + 1
    tail = content[rest_start:]
    if "=" in tail:
        # Target-specific variable assignment, e.g. ``all: CFLAGS = -O2``.
        return []
    tail = tail.split(";", 1)[0]
    normal_part, _, order_part = tail.partition("|")
    names = head.split()
    prerequisites = tuple(normal_part.split())
    order_only = tuple(order_part.split())
    return [MakefileTarget(name, prerequisites, order_only, line_number) for name in names]
