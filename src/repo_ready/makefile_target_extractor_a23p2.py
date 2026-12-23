"""Extract declared Makefile targets and their prerequisites from Makefile text.

``extractMakefileTargets(text)`` parses the text of a Makefile and returns one
:class:`MakefileTarget` per declared target name, in file order.  Nothing is
read from disk or executed.

What is read
------------
- Rule lines ``targets : prerequisites`` (single or double colon).  Every
  whitespace-separated name before the colon is a target; every name after it
  is a prerequisite.  Order-only prerequisites after ``|`` are included.
- Backslash-newline continuations are joined into one logical line; the
  reported ``line`` is the first physical line of the rule.
- Inline comments (``# ...``) and inline recipes (``; ...``) are removed.
- Target-specific variable assignments on a rule line (``all: CFLAGS=-O2``)
  declare the target but do not contribute prerequisites.

What is skipped
---------------
- blank lines and comment-only lines;
- recipe lines, i.e. lines starting with a tab, including their continuations;
- variable assignments (``=``, ``:=``, ``::=``, ``:::=``, ``?=``, ``+=``,
  ``!=``), with or without ``export``, ``override`` or ``private``;
- ``define`` ... ``endef`` blocks;
- directives such as ``include``, ``ifeq``, ``else`` and ``endif``.

Errors
------
``TypeError`` when the text is not a string.  Any other input is parsed; text
that is not a rule is skipped rather than rejected.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "MakefileTarget",
    "extractMakefileTargets",
    "extract_makefile_targets",
]

_PREFIX_RE = re.compile(r"^(?:(?:export|unexport|override|private)\s+)+")
_ASSIGN_RE = re.compile(r"^[^\s:#=]+\s*(?::{1,3}=|\?=|\+=|!=|=)")
_RULE_RE = re.compile(r"^([^:=]*?)\s*:{1,2}(?!=)(.*)$")
_OPERATOR_RE = re.compile(r"(?::{1,3}=|\?=|\+=|!=|=)")
_DIRECTIVES = frozenset(
    {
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
        "undefine",
        "export",
        "unexport",
        "override",
        "private",
    }
)


@dataclass(frozen=True)
class MakefileTarget:
    """A target declared by a rule.

    ``prerequisites`` are the names listed after the colon, in order.
    ``line`` is the 1-based line where the rule starts.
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
    """Return the targets declared in the Makefile ``text``, in file order.

    Raises ``TypeError`` when ``text`` is not a string.
    """
    if not isinstance(text, str):
        raise TypeError(f"makefile text must be a string, got {type(text).__name__}")

    targets: list[MakefileTarget] = []
    in_define = False
    for line_number, logical in _logical_lines(text):
        stripped = logical.strip()
        if not stripped or logical.startswith("\t"):
            continue
        body = _PREFIX_RE.sub("", stripped, count=1)
        head = body.split(None, 1)[0]
        if in_define:
            if head == "endef":
                in_define = False
            continue
        if head == "define":
            in_define = True
            continue
        if head in _DIRECTIVES or _ASSIGN_RE.match(body):
            continue
        match = _RULE_RE.match(body.split("#", 1)[0])
        if match is None:
            continue
        names = match.group(1).split()
        if not names:
            continue
        prerequisites = _prerequisites(match.group(2))
        for name in names:
            targets.append(MakefileTarget(name, prerequisites, line_number))
    return targets


#: Snake-case spelling of :func:`extractMakefileTargets`.
extract_makefile_targets = extractMakefileTargets


def _logical_lines(text: str) -> list[tuple[int, str]]:
    """Return ``(first_line_number, text)`` pairs with continuations joined."""
    lines: list[tuple[int, str]] = []
    pending: list[str] = []
    start = 1
    for number, raw in enumerate(text.splitlines(), start=1):
        if not pending:
            start = number
        if raw.endswith("\\"):
            pending.append(raw[:-1])
            continue
        pending.append(raw)
        lines.append((start, " ".join(pending)))
        pending = []
    if pending:
        lines.append((start, " ".join(pending)))
    return lines


def _prerequisites(rest: str) -> tuple[str, ...]:
    """Return the prerequisite names in the text after a rule's colon."""
    text = rest.split(";", 1)[0]
    operator = _OPERATOR_RE.search(text)
    if operator is not None:
        # Target-specific variable: the name just before the operator is
        # a variable, not a prerequisite, and the value is ignored.
        words = text[: operator.start()].split()
        if words:
            words.pop()
    else:
        words = text.split()
    return tuple(word for word in words if word != "|")
