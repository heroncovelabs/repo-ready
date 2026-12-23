"""Extract declared rule targets and their prerequisites from Makefile text.

``extract_makefile_targets(text)`` parses the raw text of a Makefile and
returns one :class:`MakefileTarget` per declared target name, in file order.
Nothing is read from disk or executed.

What is recognised as a rule
----------------------------
- ``a b: c d`` declares targets ``a`` and ``b``, each with prerequisites
  ``c`` and ``d``. ``a: b ; recipe`` drops the inline recipe after ``;``.
- ``a:: b`` (double-colon rules) is treated like ``a: b``.
- ``|`` (order-only marker) is removed from the prerequisite list; the
  prerequisites after it are kept in order.
- Backslash-newline continues a logical line; the reported ``line`` is the
  physical line where the logical line starts.
- Special built-in targets made of an upper-case name with a leading dot
  (``.PHONY``, ``.DEFAULT``, ``.SUFFIXES`` ...) are not reported.

What is skipped
---------------
- comments (``#`` to end of line, unless escaped as ``\\#``);
- recipe lines, i.e. lines starting with a tab;
- variable assignments (``FOO = x``, ``FOO := x``, ``FOO ?= x``, ``FOO += x``,
  ``FOO != x``, ``export``/``override`` prefixed forms) and target-specific
  variable assignments (``target: FOO = x``), which do not declare a rule;
- ``define`` ... ``endef`` blocks;
- directives such as ``include``, ``ifeq``, ``else``, ``endif``, ``vpath``.

Errors
------
``TypeError`` when ``text`` is not a ``str``; ``ValueError`` when it contains
a NUL character.  Error messages name the kind of problem, never the input.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = ["MakefileTarget", "extract_makefile_targets"]

_ASSIGNMENT_RE = re.compile(r"[ \t]*[^\s:=#]+[ \t]*(?:::=|:=|\?=|\+=|!=|=)")
_SPECIAL_TARGET_RE = re.compile(r"\.[A-Z_]+")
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
        "vpath",
        "undefine",
        "load",
    }
)
_PREFIXES = frozenset({"export", "unexport", "override"})


@dataclass(frozen=True)
class MakefileTarget:
    """One declared target name with the prerequisites of its rule.

    ``line`` is the 1-based physical line where the rule starts.
    """

    name: str
    prerequisites: tuple[str, ...]
    line: int


def _logical_lines(text: str) -> list[tuple[int, str]]:
    """Join backslash-continued physical lines into ``(line, text)`` pairs."""
    result: list[tuple[int, str]] = []
    pending: str | None = None
    pending_line = 0
    for number, raw in enumerate(text.splitlines(), start=1):
        if pending is None:
            pending = raw
            pending_line = number
        else:
            pending = pending[:-1] + " " + raw.lstrip()
        if pending.endswith("\\"):
            continue
        result.append((pending_line, pending))
        pending = None
    if pending is not None:
        result.append((pending_line, pending[:-1]))
    return result


def _strip_comment(line: str) -> str:
    """Remove a ``#`` comment, keeping escaped ``\\#`` as a literal ``#``."""
    cut = len(line)
    for index, char in enumerate(line):
        if char == "#" and (index == 0 or line[index - 1] != "\\"):
            cut = index
            break
    return line[:cut].replace("\\#", "#")


def extract_makefile_targets(text: str) -> tuple[MakefileTarget, ...]:
    """Return the rule targets declared in Makefile ``text``, in file order."""
    if not isinstance(text, str):
        raise TypeError("makefile text must be a str")
    if "\x00" in text:
        raise ValueError("makefile text must not contain NUL characters")

    targets: list[MakefileTarget] = []
    in_define = False
    for line_no, logical in _logical_lines(text):
        if in_define:
            if logical.strip() == "endef":
                in_define = False
            continue
        if logical.startswith("\t"):
            continue

        stripped = _strip_comment(logical).strip()
        if not stripped:
            continue
        words = stripped.split()
        head = words[0]
        if head == "define" or (head in _PREFIXES and words[1:2] == ["define"]):
            in_define = True
            continue
        if head in _DIRECTIVES or head in _PREFIXES:
            continue
        if _ASSIGNMENT_RE.match(stripped):
            continue
        if ":" not in stripped:
            continue

        head_part, _, tail = stripped.partition(":")
        if tail.startswith(":"):
            tail = tail[1:]
        tail = tail.partition(";")[0]
        if _ASSIGNMENT_RE.match(tail):
            continue

        names = head_part.split()
        prerequisites = tuple(token for token in tail.split() if token != "|")
        for name in names:
            if _SPECIAL_TARGET_RE.fullmatch(name):
                continue
            targets.append(MakefileTarget(name, prerequisites, line_no))
    return tuple(targets)
