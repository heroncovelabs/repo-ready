"""Extract declared Makefile targets and their prerequisites from text.

``extractMakefileTargets(text)`` scans the source of a Makefile and returns one
:class:`MakefileTarget` per target name declared by a rule, in file order.
Nothing is read from disk or executed.

What is extracted
-----------------
- Rule lines ``targets : prerequisites [; recipe]`` and double-colon rules
  ``targets :: prerequisites``.  A rule with several targets yields one record
  per target, all sharing the same prerequisites.
- Prerequisites are the whitespace-separated words after the colon, including
  order-only prerequisites after ``|`` (the ``|`` itself is dropped).  Any
  inline ``; recipe`` text is ignored.
- ``line`` is the 1-based physical line where the rule starts.

What is skipped
---------------
- Comment lines and trailing ``#`` comments (a ``#`` preceded by a backslash
  does not start a comment).
- Recipe lines: any line whose first character is a tab.
- Variable assignments (``=``, ``:=``, ``::=``, ``?=``, ``+=``, ``!=``), with
  or without ``export``/``override``/``private``, and target-specific variable
  assignments such as ``all: CFLAGS := -g``.
- ``define`` ... ``endef`` bodies and conditional or include directives.

Lines are joined across trailing backslashes before they are classified.
Line endings may be ``\\n``, ``\\r\\n`` or ``\\r``.

Errors
------
``TypeError`` when ``text`` is not a string.  ``ValueError`` when a rule line
has a colon but no target name before it.  Error messages name the kind of
value or the line number, never the text itself.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass

__all__ = [
    "MakefileTarget",
    "extractMakefileTargets",
    "extract_makefile_targets",
]

_ASSIGN_RE = re.compile(
    r"^(?:(?:export|override|private)\s+)*[^\s:=]+\s*(?::{1,2}=|\?=|\+=|!=|=)"
)
_TARGET_SPECIFIC_RE = re.compile(
    r"^\s*(?:(?:export|override|private)\s+)*[^\s:=]+\s*(?::{1,2}=|\?=|\+=|!=|=)"
)
_DEFINE_RE = re.compile(r"^(?:(?:export|override|private)\s+)*define(?:\s|$)")
_DIRECTIVES = frozenset(
    {
        "include",
        "-include",
        "sinclude",
        "ifeq",
        "ifneq",
        "ifdef",
        "ifndef",
        "else",
        "endif",
        "export",
        "unexport",
        "override",
        "vpath",
        "undefine",
        "load",
    }
)


@dataclass(frozen=True)
class MakefileTarget:
    """One target name declared by a rule.

    ``prerequisites`` keeps the order written in the rule.  ``line`` is the
    1-based line where the rule starts.
    """

    name: str
    prerequisites: tuple[str, ...]
    line: int

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-ready view of the target."""
        return {
            "name": self.name,
            "prerequisites": list(self.prerequisites),
            "line": self.line,
        }


def extractMakefileTargets(text: str) -> list[MakefileTarget]:
    """Return the targets declared in the Makefile source ``text``.

    Raises ``TypeError`` when ``text`` is not a string and ``ValueError`` when
    a rule line has no target name before its colon.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}")

    targets: list[MakefileTarget] = []
    in_define = False
    for lineno, raw, logical in _logical_lines(text):
        if in_define:
            if _first_word(logical) == "endef":
                in_define = False
            continue
        if raw.startswith("\t"):
            continue
        content = _strip_comment(logical).strip()
        if not content:
            continue
        if _DEFINE_RE.match(content):
            in_define = True
            continue
        if _ASSIGN_RE.match(content):
            continue
        if _first_word(content) in _DIRECTIVES:
            continue
        colon = content.find(":")
        if colon == -1:
            continue
        separator = 2 if content.startswith("::", colon) else 1
        rest = content[colon + separator :]
        if _TARGET_SPECIFIC_RE.match(rest):
            continue
        names = content[:colon].split()
        if not names:
            raise ValueError(f"line {lineno}: rule has no target name")
        prerequisites = tuple(
            word for word in rest.split(";", 1)[0].split() if word != "|"
        )
        for name in names:
            targets.append(MakefileTarget(name, prerequisites, lineno))
    return targets


#: Snake-case spelling of :func:`extractMakefileTargets`.
extract_makefile_targets = extractMakefileTargets


def _logical_lines(text: str) -> Iterator[tuple[int, str, str]]:
    """Yield ``(line number, raw first physical line, joined logical line)``."""
    physical = text.splitlines()
    index = 0
    while index < len(physical):
        start = index
        pieces: list[str] = []
        while physical[index].endswith("\\") and index + 1 < len(physical):
            pieces.append(physical[index][:-1] + " ")
            index += 1
        pieces.append(physical[index])
        yield start + 1, physical[start], "".join(pieces)
        index += 1


def _strip_comment(line: str) -> str:
    """Remove a ``#`` comment that is not escaped by a backslash."""
    for position, char in enumerate(line):
        if char == "#" and (position == 0 or line[position - 1] != "\\"):
            return line[:position]
    return line


def _first_word(line: str) -> str:
    words = line.split(None, 1)
    return words[0] if words else ""
