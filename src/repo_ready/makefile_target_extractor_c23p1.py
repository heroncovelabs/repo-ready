"""Extract declared Makefile target names and prerequisites from raw text.

``extract_makefile_targets(text)`` scans the text of a Makefile and returns one
:class:`MakefileTarget` per target name declared by a rule, in the order the
rules appear.  Only the text is inspected -- nothing is read from disk or
executed.

Skipped constructs:

- comments (whole-line and trailing ``#`` comments, ``\\#`` is kept);
- recipe lines (logical lines whose first character is a tab), including
  backslash-continued recipe lines;
- variable assignments (``=``, ``:=``, ``::=``, ``?=``, ``+=``, ``!=``, with
  optional ``export``/``override``/``private`` prefixes), including
  target-specific assignments such as ``target: VAR = value``;
- ``define`` ... ``endef`` blocks and conditional or include directives.

Backslash-newline continuations are joined before parsing.  Prerequisites are
the words after the ``:`` (or ``::``) up to any ``;`` that starts an inline
recipe; order-only prerequisites after ``|`` are included in their written
order.

Errors
------
``TypeError`` when ``text`` is not a ``str``.  Error messages name the type of
the value at fault, never the value itself.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "MakefileTarget",
    "extractMakefileTargets",
    "extract_makefile_targets",
]

_ASSIGN_RE = re.compile(
    r"^(?:(?:export|override|private|unexport)\s+)*[^\s:#=]+\s*"
    r"(?:::=|:=|\?=|\+=|!=|=)"
)
_RULE_RE = re.compile(r"^(?P<targets>[^:=]*?)\s*(?P<sep>::?)(?!=)(?P<rest>.*)$")
_DIRECTIVES = frozenset(
    {
        "endef",
        "undefine",
        "ifeq",
        "ifneq",
        "ifdef",
        "ifndef",
        "else",
        "endif",
        "include",
        "-include",
        "sinclude",
        "vpath",
        "export",
        "unexport",
        "override",
        "load",
    }
)


@dataclass(frozen=True)
class MakefileTarget:
    """One target name declared by a rule.

    ``prerequisites`` is the tuple of words listed after the rule's colon;
    ``line`` is the 1-based line where the rule starts.
    """

    name: str
    prerequisites: tuple[str, ...]
    line: int


def _strip_comment(line: str) -> str:
    """Return ``line`` without its trailing ``#`` comment (``\\#`` is kept)."""
    index = 0
    while index < len(line):
        if line[index] == "#" and (index == 0 or line[index - 1] != "\\"):
            return line[:index]
        index += 1
    return line


def _logical_lines(text: str) -> list[tuple[int, str]]:
    """Join backslash-newline continuations; yield (start line, text)."""
    result: list[tuple[int, str]] = []
    buffer: str | None = None
    start = 0
    for number, physical in enumerate(text.splitlines(), start=1):
        if buffer is None:
            start = number
            buffer = ""
        if physical.endswith("\\"):
            buffer += physical[:-1] + " "
            continue
        result.append((start, buffer + physical))
        buffer = None
    if buffer is not None:
        result.append((start, buffer))
    return result


def extract_makefile_targets(text: str) -> list[MakefileTarget]:
    """Return the targets declared by rules in ``text``, in appearance order.

    A rule such as ``a b: c d`` yields two records, one for ``a`` and one for
    ``b``, both with prerequisites ``("c", "d")``.

    Raises ``TypeError`` when ``text`` is not a string.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, not {type(text).__name__}")

    targets: list[MakefileTarget] = []
    in_define = False
    for line_number, logical in _logical_lines(text):
        if logical.startswith("\t"):
            continue
        stripped = _strip_comment(logical).strip()
        if not stripped:
            continue
        first = stripped.split(None, 1)[0]
        if in_define:
            if first == "endef":
                in_define = False
            continue
        if first == "define":
            in_define = True
            continue
        if first in _DIRECTIVES or _ASSIGN_RE.match(stripped):
            continue
        match = _RULE_RE.match(stripped)
        if match is None:
            continue
        names = match.group("targets").split()
        rest = match.group("rest").split(";", 1)[0]
        if not names or _ASSIGN_RE.match(rest.strip()):
            continue
        normal, _, order_only = rest.partition("|")
        prerequisites = tuple(normal.split() + order_only.split())
        for name in names:
            targets.append(MakefileTarget(name, prerequisites, line_number))
    return targets


extractMakefileTargets = extract_makefile_targets
