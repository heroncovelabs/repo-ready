"""Extract declared Makefile target names and prerequisites from Makefile text.

``extract_makefile_targets(text)`` parses the text of a Makefile and returns one
:class:`MakefileTarget` per declared target name, in declaration order.  Nothing
is read from disk or executed.

What is read
------------
- Rule lines ``targets : prerequisites`` (also ``::`` double-colon rules).  Each
  whitespace-separated word before the colon is a target name; every word after
  the colon is a prerequisite.  Order-only prerequisites (after ``|``) are kept
  in the prerequisite list, without the ``|`` marker.  Text after ``;`` on a
  rule line is an inline recipe and is dropped.
- Rules that share a line share the same prerequisites, so ``a b: c`` yields
  ``a`` and ``b``, each with prerequisite ``c``.
- Pattern rules and special targets such as ``.PHONY`` are returned like any
  other rule.

What is skipped
---------------
- Comments: ``#`` to end of line, unless escaped as ``\\#``.
- Recipes: any line starting with a tab.
- Variable assignments: ``NAME = v``, ``:=``, ``::=``, ``:::=``, ``?=``, ``+=``,
  ``!=``, optionally prefixed by ``export``, ``override`` or ``private``.
- Target-specific variables such as ``target: NAME = v``: the target is
  returned with no prerequisites.
- Directives such as ``include``, ``ifeq``, ``define`` and ``vpath``.
- Blank lines.

Logical lines ending in a backslash are joined with the following physical
line.  The reported line number is the 1-based line where the logical line
starts.

Errors
------
``TypeError`` when ``text`` is not a string.  ``ValueError`` when ``text``
contains a NUL character.  Error messages never repeat the input text.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass

__all__ = [
    "MakefileTarget",
    "extract_makefile_targets",
    "extractMakefileTargets",
]

_ASSIGNMENT = re.compile(
    r"^\s*(?:(?:export|override|private)\s+)*[A-Za-z_][\w.\-]*\s*"
    r"(?::{1,3}=|\?=|\+=|!=|=)"
)
_TARGET_SPECIFIC = re.compile(r"^\s*[A-Za-z_][\w.\-]*\s*(?::{1,3}=|\?=|\+=|!=|=)")
_DIRECTIVES = frozenset(
    {
        "-include",
        "sinclude",
        "include",
        "define",
        "endef",
        "undefine",
        "ifeq",
        "ifneq",
        "ifdef",
        "ifndef",
        "else",
        "endif",
        "vpath",
        "export",
        "unexport",
        "override",
        "load",
    }
)


@dataclass(frozen=True)
class MakefileTarget:
    """One declared target name with its prerequisites.

    ``line`` is the 1-based line number where the rule starts.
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


def extract_makefile_targets(text: str) -> list[MakefileTarget]:
    """Return the declared targets of the Makefile ``text`` in declaration order.

    Raises ``TypeError`` when ``text`` is not a string and ``ValueError`` when
    it contains a NUL character.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}")
    if "\x00" in text:
        raise ValueError("text must not contain NUL characters")

    targets: list[MakefileTarget] = []
    for line_number, logical in _logical_lines(text):
        if logical.startswith("\t"):
            continue  # recipe line
        content = _strip_comment(logical).strip()
        if not content or _ASSIGNMENT.match(content):
            continue
        targets.extend(_parse_rule(content, line_number))
    return targets


#: CamelCase spelling of :func:`extract_makefile_targets`.
extractMakefileTargets = extract_makefile_targets


def _logical_lines(text: str) -> Iterator[tuple[int, str]]:
    """Yield ``(start_line, text)`` for each logical line of the Makefile.

    The first physical line of a logical line decides whether it is a recipe,
    so a recipe that continues onto several tab-indented lines stays a recipe.
    """
    physical = text.replace("\r\n", "\n").split("\n")
    buffer: str | None = None
    start = 0
    for number, line in enumerate(physical, start=1):
        if buffer is None:
            start = number
            buffer = line
        else:
            buffer = f"{buffer} {line}"
        if buffer.endswith("\\"):
            buffer = buffer[:-1]
            continue
        yield start, buffer
        buffer = None
    if buffer is not None:
        yield start, buffer


def _strip_comment(line: str) -> str:
    """Remove a ``#`` comment, honouring escaped ``\\#``."""
    index = line.find("#")
    while index > 0 and line[index - 1] == "\\":
        index = line.find("#", index + 1)
    if index == -1:
        return line.replace("\\#", "#")
    return line[:index].replace("\\#", "#")


def _parse_rule(content: str, line_number: int) -> list[MakefileTarget]:
    """Return the targets declared by one rule line, or ``[]`` if it is not a rule."""
    if ":" not in content:
        return []
    head, _, tail = content.partition(":")
    if tail.startswith(":"):
        tail = tail[1:]
    names = head.split()
    if not names or names[0] in _DIRECTIVES:
        return []
    tail = tail.split(";", 1)[0]
    if _TARGET_SPECIFIC.match(tail):
        prerequisites: tuple[str, ...] = ()
    else:
        prerequisites = tuple(word for word in tail.split() if word != "|")
    return [MakefileTarget(name, prerequisites, line_number) for name in names]
