"""Extract the targets a Makefile declares, with their prerequisites.

``extract_makefile_targets(text)`` reads Makefile source text (nothing is run
or expanded) and returns one :class:`MakefileTarget` per declared target, in
the order targets first appear.

Lines
    Physical lines ending in an odd number of backslashes are joined with the
    next line.  ``#`` starts a comment unless written as ``\\#``.  Lines
    beginning with a tab are recipe lines and are skipped, as are blank and
    comment-only lines, the bodies of ``define`` ... ``endef`` blocks and
    directive lines (``include``, ``ifeq``, ``export``, ``vpath``, ...).

Assignments
    A line is a variable assignment, and is skipped, when an ``=`` appears
    before the first rule colon (``=``, ``?=``, ``+=``, ``!=``) or the colon
    is part of ``:=``, ``::=`` or ``:::=``.  Rule lines whose prerequisite
    part holds an ``=`` are target-specific variable assignments and are
    skipped too.  Colons and ``=`` inside ``$(...)`` / ``${...}`` references
    are never treated as separators.

Rules
    ``targets: prerequisites | order-only prerequisites ; recipe`` declares
    every whitespace-separated target.  Double-colon rules are read like
    single-colon ones, static pattern rules (``objs: %.o: %.c``) report the
    prerequisite patterns after the second colon, and an inline ``; recipe``
    is ignored.  Special targets such as ``.PHONY`` are reported like any
    other target.  When a target appears in several rules its prerequisites
    are merged in first-seen order without duplicates, and a prerequisite
    listed as both normal and order-only counts as normal only.

Errors
    Non-``str`` input raises ``TypeError``.  NUL characters, a rule with no
    target (``: foo``), a line that is neither a rule, an assignment, a
    directive nor a bare ``$(...)`` expansion, and an unterminated ``define``
    raise ``ValueError`` naming the offending line number.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

__all__ = ["MakefileTarget", "extract_makefile_targets"]

#: First words of lines that are make directives rather than rules.
_DIRECTIVES = frozenset(
    {
        "-include",
        "else",
        "endef",
        "endif",
        "export",
        "ifdef",
        "ifeq",
        "ifndef",
        "ifneq",
        "include",
        "override",
        "private",
        "sinclude",
        "undefine",
        "unexport",
        "vpath",
    }
)

#: Modifiers that may precede ``define`` on the line opening a define block.
_DEFINE_MODIFIERS = frozenset({"export", "override", "private"})


@dataclass(frozen=True)
class MakefileTarget:
    """A declared target, its prerequisites and the line declaring it first.

    ``line`` is the 1-based physical line on which the target's first rule
    starts.
    """

    name: str
    prerequisites: tuple[str, ...]
    order_only: tuple[str, ...]
    line: int


@dataclass
class _Collected:
    """Accumulated state for one target across all of its rules."""

    line: int
    prerequisites: list[str]
    order_only: list[str]


def extract_makefile_targets(text: str) -> list[MakefileTarget]:
    """Return the targets declared in Makefile ``text`` in first-seen order.

    See the module docstring for which lines are read and how rules are
    parsed.
    """
    if not isinstance(text, str):
        raise TypeError(f"makefile text must be str, not {type(text).__name__}")
    if "\x00" in text:
        raise ValueError("makefile text must not contain NUL characters")

    collected: dict[str, _Collected] = {}
    define_depth = 0
    define_line = 0
    for number, line in _logical_lines(text):
        code = _strip_comment(line).strip()
        if define_depth:
            if _opens_define(code):
                define_depth += 1
            elif code.split()[:1] == ["endef"]:
                define_depth -= 1
            continue
        if line.startswith("\t") or not code:
            continue
        if _opens_define(code):
            define_depth, define_line = 1, number
            continue
        if code.split()[0] in _DIRECTIVES:
            continue
        rule = _parse_rule(code, number)
        if rule is None:
            continue
        targets, prerequisites, order_only = rule
        for target in targets:
            entry = collected.setdefault(target, _Collected(number, [], []))
            _extend_unique(entry.prerequisites, prerequisites)
            _extend_unique(entry.order_only, order_only)
    if define_depth:
        raise ValueError(f"line {define_line}: define block is not closed by endef")

    return [
        MakefileTarget(
            name=name,
            prerequisites=tuple(entry.prerequisites),
            order_only=tuple(p for p in entry.order_only if p not in entry.prerequisites),
            line=entry.line,
        )
        for name, entry in collected.items()
    ]


def _logical_lines(text: str) -> Iterator[tuple[int, str]]:
    """Yield ``(first physical line number, line)`` with continuations joined."""
    lines = text.splitlines()
    index = 0
    while index < len(lines):
        start = index
        line = lines[index]
        while _continues(line) and index + 1 < len(lines):
            index += 1
            line = f"{line[:-1].rstrip()} {lines[index].lstrip()}"
        if _continues(line):
            line = line[:-1]
        yield start + 1, line
        index += 1


def _continues(line: str) -> bool:
    """Return whether ``line`` ends in an unescaped continuation backslash."""
    return (len(line) - len(line.rstrip("\\"))) % 2 == 1


def _strip_comment(line: str) -> str:
    """Return ``line`` without its comment, turning ``\\#`` into ``#``."""
    kept: list[str] = []
    index = 0
    while index < len(line):
        char = line[index]
        if char == "\\" and line[index + 1 : index + 2] == "#":
            kept.append("#")
            index += 2
            continue
        if char == "#":
            break
        kept.append(char)
        index += 1
    return "".join(kept)


def _opens_define(code: str) -> bool:
    """Return whether ``code`` opens a ``define`` block."""
    words = code.split()
    if "define" not in words:
        return False
    position = words.index("define")
    return all(word in _DEFINE_MODIFIERS for word in words[:position])


def _parse_rule(code: str, number: int) -> tuple[list[str], list[str], list[str]] | None:
    """Split a rule line into targets, prerequisites and order-only ones.

    Returns ``None`` for assignments and bare ``$(...)`` expansions.
    """
    colon = _find_top_level(code, ":")
    equals = _find_top_level(code, "=")
    if colon < 0:
        if equals >= 0 or code.startswith("$"):
            return None
        raise ValueError(f"line {number}: expected a rule or variable assignment")
    if 0 <= equals < colon:
        return None
    end = colon
    while end < len(code) and code[end] == ":":
        end += 1
    if code[end : end + 1] == "=":
        return None

    targets = _split_words(code[:colon])
    if not targets:
        raise ValueError(f"line {number}: rule has no target")
    rest = code[end:]
    semicolon = _find_top_level(rest, ";")
    if semicolon >= 0:
        rest = rest[:semicolon]
    if _find_top_level(rest, "=") >= 0:
        return None
    pattern_colon = _find_top_level(rest, ":")
    if pattern_colon >= 0:
        rest = rest[pattern_colon + 1 :]
    bar = _find_top_level(rest, "|")
    if bar >= 0:
        return targets, _split_words(rest[:bar]), _split_words(rest[bar + 1 :])
    return targets, _split_words(rest), []


def _top_level_mask(text: str) -> list[bool]:
    """Flag each character of ``text`` that lies outside variable references."""
    mask: list[bool] = []
    depth = 0
    after_dollar = False
    for char in text:
        if after_dollar:
            mask.append(False)
            if char in "({":
                depth += 1
            after_dollar = False
        elif char == "$":
            mask.append(False)
            after_dollar = True
        elif depth:
            mask.append(False)
            if char in "({":
                depth += 1
            elif char in ")}":
                depth -= 1
        else:
            mask.append(True)
    return mask


def _find_top_level(text: str, target: str) -> int:
    """Return the index of the first top-level ``target`` character, or -1."""
    for index, (char, top) in enumerate(zip(text, _top_level_mask(text))):
        if top and char == target:
            return index
    return -1


def _split_words(text: str) -> list[str]:
    """Split ``text`` on top-level whitespace, keeping references whole."""
    words: list[str] = []
    current: list[str] = []
    for char, top in zip(text, _top_level_mask(text)):
        if top and char.isspace():
            if current:
                words.append("".join(current))
                current = []
        else:
            current.append(char)
    if current:
        words.append("".join(current))
    return words


def _extend_unique(items: list[str], new: list[str]) -> None:
    """Append each of ``new`` to ``items`` unless already present."""
    for item in new:
        if item not in items:
            items.append(item)
