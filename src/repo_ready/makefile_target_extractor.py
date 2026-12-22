"""Extract declared Makefile targets and prerequisites from text.

Comments, recipe lines, variable assignments (including target-specific
ones), conditional/include directives and ``define`` blocks are skipped.
Output is deterministic and follows source order.

Errors: ``TypeError`` when the input is not a ``str``; ``ValueError`` when
it contains a NUL character.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = ["MakefileRule", "extract_makefile_rules", "extract_target_names"]

_ASSIGN = re.compile(r"^[^:=]*?(?:::=|:::=|:=|\?=|\+=|!=|=)")
_DIRECTIVES = frozenset(
    {
        "include", "-include", "sinclude", "ifeq", "ifneq", "ifdef", "ifndef",
        "else", "endif", "export", "unexport", "override", "vpath", "undefine",
        "private",
    }
)


@dataclass(frozen=True)
class MakefileRule:
    """One rule header: targets with normal and order-only prerequisites."""

    targets: tuple[str, ...]
    prerequisites: tuple[str, ...]
    order_only: tuple[str, ...]
    line: int


def _logical_lines(text: str) -> list[tuple[int, str, bool]]:
    """Join backslash continuations; return (line, text, starts_with_tab)."""
    out: list[tuple[int, str, bool]] = []
    raw = text.splitlines()
    i = 0
    while i < len(raw):
        start = i + 1
        line = raw[i]
        tab = line.startswith("\t")
        while line.endswith("\\") and i + 1 < len(raw):
            i += 1
            line = line[:-1] + " " + raw[i].lstrip()
        out.append((start, line, tab))
        i += 1
    return out


def _strip_comment(line: str) -> str:
    out = []
    i = 0
    while i < len(line):
        ch = line[i]
        if ch == "\\" and i + 1 < len(line):
            out.append(line[i : i + 2])
            i += 2
            continue
        if ch == "#":
            break
        out.append(ch)
        i += 1
    return "".join(out)


def _is_assignment(text: str) -> bool:
    m = _ASSIGN.match(text)
    if not m:
        return False
    # "a: b" is a rule; ":=" forms are assignments. A plain "=" counts only
    # when no rule colon precedes it.
    return not (m.group(0).endswith("=") and ":" in m.group(0)[:-1]
                and not m.group(0).endswith((":=", "::=", ":::=")))


def extract_makefile_rules(text: str) -> tuple[MakefileRule, ...]:
    """Return every declared rule header in ``text`` in source order."""
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if "\x00" in text:
        raise ValueError("text must not contain NUL characters")
    rules: list[MakefileRule] = []
    define_depth = 0
    for number, line, tab in _logical_lines(text):
        words = line.split()
        first = words[0] if words else ""
        if first == "define":
            define_depth += 1
            continue
        if define_depth:
            if first == "endef":
                define_depth -= 1
            continue
        if tab:
            continue
        body = _strip_comment(line).strip()
        if not body:
            continue
        if body.split()[0] in _DIRECTIVES:
            continue
        if ":" not in body or _is_assignment(body):
            continue
        head, _, rest = body.partition(":")
        if rest.startswith(":"):
            rest = rest[1:]
        rest = rest.split(";", 1)[0]
        if _is_assignment(rest.strip()) or "=" in rest.split("|")[0] and re.match(
            r"^\s*[^\s:]+\s*(?:\?|\+|!|:)?=", rest
        ):
            continue
        targets = tuple(head.split())
        if not targets:
            continue
        if all(t.startswith(".") and t[1:].isupper() for t in targets):
            continue
        normal, _, oo = rest.partition("|")
        rules.append(
            MakefileRule(targets, tuple(normal.split()), tuple(oo.split()), number)
        )
    return tuple(rules)


def extract_target_names(text: str) -> tuple[str, ...]:
    """Return unique declared target names, sorted."""
    names = {t for rule in extract_makefile_rules(text) for t in rule.targets}
    return tuple(sorted(names))
