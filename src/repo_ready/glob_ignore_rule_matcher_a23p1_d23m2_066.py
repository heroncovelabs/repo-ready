"""Evaluate ``.gitignore``-style rules against POSIX relative paths.

The matcher is pure: it never reads the filesystem, so the caller says whether
a path is a directory (``is_dir=True`` or a trailing ``/``).

Rule syntax, following ``gitignore(5)``:

- Blank lines and lines starting with ``#`` are skipped; ``\\#`` and ``\\!``
  start a literal ``#`` or ``!``.  Trailing spaces are dropped unless escaped.
- A leading ``!`` re-includes paths; the last matching rule wins.
- A trailing ``/`` restricts a rule to directories.
- A rule with a ``/`` at its start or middle is relative to the root; any
  other rule matches the final name at every depth.
- ``*``, ``?`` and ``[...]`` never match ``/``.  A leading ``**/`` or a middle
  ``/**/`` matches zero or more directories and a trailing ``/**`` matches
  everything inside.  Other runs of ``*`` behave like a single ``*``, as the
  manual states (Git itself can be looser for ``**`` glued to a literal
  prefix, such as ``a**/b``).
- A malformed rule (unclosed ``[``, unknown ``[:class:]`` or dangling ``\\``)
  matches nothing.

As in Git, a path below an ignored directory is ignored and cannot be
re-included by a later ``!`` rule.  Matching is case-sensitive, works on
characters rather than bytes and takes time proportional to pattern length
times path length for each rule and path prefix.
Only the Python standard library is used and results are fully deterministic.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

__all__ = [
    "IgnoreMatcher",
    "IgnoreRule",
    "MatchResult",
    "is_ignored",
    "normalize_path",
    "parse_rules",
]

_DIGIT = (("0", "9"),)
_UPPER = (("A", "Z"),)
_LOWER = (("a", "z"),)
_ALPHA = _UPPER + _LOWER
_ALNUM = _ALPHA + _DIGIT
# ASCII-only, like Git's wildmatch.
_POSIX_CLASSES: dict[str, tuple[tuple[str, str], ...]] = {
    "alnum": _ALNUM,
    "alpha": _ALPHA,
    "blank": ((" ", " "), ("\t", "\t")),
    "cntrl": (("\x00", "\x1f"), ("\x7f", "\x7f")),
    "digit": _DIGIT,
    "graph": (("!", "~"),),
    "lower": _LOWER,
    "print": ((" ", "~"),),
    "punct": (("!", "/"), (":", "@"), ("[", "`"), ("{", "~")),
    "space": ((" ", " "), ("\t", "\r")),
    "upper": _UPPER,
    "xdigit": _DIGIT + (("A", "F"), ("a", "f")),
}


@dataclass(frozen=True)
class _Token:
    """One compiled pattern element.

    ``kind`` is ``"char"``, ``"any"`` (``?``), ``"class"``, ``"star"``,
    ``"dirs"`` (``**/``) or ``"rest"`` (a final ``**``).
    """

    kind: str
    char: str = ""
    negated: bool = False
    ranges: tuple[tuple[str, str], ...] = ()

    def accepts(self, char: str) -> bool:
        """Whether a single-character token matches ``char``."""
        if self.kind == "char":
            return char == self.char
        if char == "/":
            return False
        if self.kind == "any":
            return True
        return any(low <= char <= high for low, high in self.ranges) != self.negated


@dataclass(frozen=True)
class IgnoreRule:
    """One effective line of an ignore file.

    ``line`` is the 1-based line number and ``source`` the line without its
    ending and insignificant trailing spaces.  ``pattern`` is ``source``
    without the ``!``, leading ``/`` and trailing ``/`` markers.
    """

    line: int
    source: str
    pattern: str
    negated: bool
    directory_only: bool
    anchored: bool
    _tokens: tuple[_Token, ...] | None = field(repr=False, compare=False)

    def matches(self, path: str, *, is_dir: bool = False) -> bool:
        """Whether this rule targets ``path`` itself.

        Negation and ignored parent directories are not considered here; use
        :class:`IgnoreMatcher` for the effective decision.
        """
        path, is_dir = normalize_path(path, is_dir=is_dir)
        return self._matches(path, is_dir)

    def _matches(self, path: str, is_dir: bool) -> bool:
        if self._tokens is None or (self.directory_only and not is_dir):
            return False
        text = path if self.anchored else path.rsplit("/", 1)[-1]
        return _match(self._tokens, text)


@dataclass(frozen=True)
class MatchResult:
    """The decision for one path.

    ``rule`` is the deciding rule, or ``None`` when no rule matched.
    ``matched_path`` is what that rule matched: the path itself or, for a path
    inside an ignored directory, that directory.
    """

    path: str
    is_dir: bool
    ignored: bool
    rule: IgnoreRule | None = None
    matched_path: str | None = None


def normalize_path(path: str, *, is_dir: bool = False) -> tuple[str, bool]:
    """Return ``(path, is_dir)`` for a repository-relative POSIX path.

    ``.`` and empty components are dropped and a trailing ``/`` (or ``/.``)
    marks a directory.  A backslash is an ordinary filename character.  Raises
    ``TypeError`` for non-strings and ``ValueError`` for empty, absolute or
    root-only paths, ``..`` components and NUL characters.
    """
    if not isinstance(path, str):
        raise TypeError(f"path must be a string, got {type(path).__name__}")
    if path.startswith("/"):
        raise ValueError(f"path must be relative: {path!r}")
    if "\x00" in path:
        raise ValueError(f"path must not contain NUL: {path!r}")
    raw = path.split("/")
    parts = [part for part in raw if part not in ("", ".")]
    if not parts:
        raise ValueError(f"path must name a file or directory: {path!r}")
    if ".." in parts:
        raise ValueError(f"path must not contain '..': {path!r}")
    return "/".join(parts), is_dir or raw[-1] in ("", ".")


def parse_rules(text: str) -> tuple[IgnoreRule, ...]:
    """Parse the contents of an ignore file into rules, in file order."""
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}")
    lines = text.removeprefix("\ufeff").split("\n")
    rules = (_parse_line(number, line) for number, line in enumerate(lines, start=1))
    return tuple(rule for rule in rules if rule is not None)


class IgnoreMatcher:
    """Apply one ordered set of rules, rooted at the repository root."""

    def __init__(self, rules: Iterable[IgnoreRule] = ()) -> None:
        self.rules: tuple[IgnoreRule, ...] = tuple(rules)

    @classmethod
    def from_text(cls, text: str) -> IgnoreMatcher:
        """Build a matcher from the contents of an ignore file."""
        return cls(parse_rules(text))

    def match(self, path: str, *, is_dir: bool = False) -> MatchResult:
        """Return the effective decision for ``path`` and the rule behind it."""
        path, is_dir = normalize_path(path, is_dir=is_dir)
        parts = path.split("/")
        for depth in range(1, len(parts)):
            parent = "/".join(parts[:depth])
            rule = self._last_match(parent, True)
            if rule is not None and not rule.negated:
                return MatchResult(path, is_dir, True, rule, parent)
        rule = self._last_match(path, is_dir)
        if rule is None:
            return MatchResult(path, is_dir, False)
        return MatchResult(path, is_dir, not rule.negated, rule, path)

    def is_ignored(self, path: str, *, is_dir: bool = False) -> bool:
        """Whether ``path`` is ignored."""
        return self.match(path, is_dir=is_dir).ignored

    def filter(self, paths: Iterable[str]) -> tuple[str, ...]:
        """Return the included paths, normalized, de-duplicated and sorted.

        Mark directories with a trailing ``/``; it is kept in the output.
        """
        included = set()
        for path in paths:
            result = self.match(path)
            if not result.ignored:
                included.add(result.path + ("/" if result.is_dir else ""))
        return tuple(sorted(included))

    def _last_match(self, path: str, is_dir: bool) -> IgnoreRule | None:
        for rule in reversed(self.rules):
            if rule._matches(path, is_dir):
                return rule
        return None


def is_ignored(text: str, path: str, *, is_dir: bool = False) -> bool:
    """Whether the ignore file contents ``text`` ignore ``path``."""
    return IgnoreMatcher.from_text(text).is_ignored(path, is_dir=is_dir)


def _trim_trailing_spaces(line: str) -> str:
    end = index = 0
    while index < len(line):
        if line[index] == "\\":
            index += 2
            end = index
            continue
        if line[index] != " ":
            end = index + 1
        index += 1
    return line[:end]


def _parse_line(number: int, line: str) -> IgnoreRule | None:
    source = _trim_trailing_spaces(line.removesuffix("\r"))
    if not source or source.startswith("#"):
        return None
    negated = source.startswith("!")
    pattern = source[1:] if negated else source
    directory_only = pattern.endswith("/")
    pattern = pattern.removesuffix("/")
    anchored = "/" in pattern
    pattern = pattern.removeprefix("/")
    if not pattern:
        return None
    return IgnoreRule(
        number, source, pattern, negated, directory_only, anchored, _compile(pattern)
    )


def _compile(pattern: str) -> tuple[_Token, ...] | None:
    """Compile ``pattern`` into tokens, or ``None`` when it is malformed."""
    tokens: list[_Token] = []
    index, length = 0, len(pattern)
    while index < length:
        char = pattern[index]
        if char == "*":
            end = index
            while end < length and pattern[end] == "*":
                end += 1
            whole_segment = end - index > 1 and (index == 0 or pattern[index - 1] == "/")
            if whole_segment and end == length:
                tokens.append(_Token("rest"))
            elif whole_segment and pattern[end] == "/":
                tokens.append(_Token("dirs"))
                end += 1
            else:
                tokens.append(_Token("star"))
            index = end
            continue
        if char == "[":
            parsed = _compile_class(pattern, index + 1)
            if parsed is None:
                return None
            token, index = parsed
            tokens.append(token)
            continue
        if char == "?":
            tokens.append(_Token("any"))
        elif char == "\\":
            index += 1
            if index == length:
                return None
            tokens.append(_Token("char", pattern[index]))
        else:
            tokens.append(_Token("char", char))
        index += 1
    return tuple(tokens)


def _compile_class(pattern: str, index: int) -> tuple[_Token, int] | None:
    """Parse a bracket expression whose body starts at ``index``.

    Returns the token and the index after the closing ``]``, or ``None``.
    """
    length = len(pattern)
    negated = index < length and pattern[index] in "!^"
    index += negated
    ranges: list[tuple[str, str]] = []
    first = True
    while index < length:
        char = pattern[index]
        if char == "]" and not first:
            return _Token("class", negated=negated, ranges=tuple(ranges)), index + 1
        first = False
        if pattern.startswith("[:", index):
            close = pattern.find("]", index + 2)
            if close > index + 2 and pattern[close - 1] == ":":
                named = _POSIX_CLASSES.get(pattern[index + 2 : close - 1])
                if named is None:
                    return None
                ranges.extend(named)
                index = close + 1
                continue
        if char == "\\":
            index += 1
            if index == length:
                return None
            char = pattern[index]
        high = char
        if index + 2 < length and pattern[index + 1] == "-" and pattern[index + 2] != "]":
            index += 2
            if pattern[index] == "\\":
                index += 1
                if index == length:
                    return None
            high = pattern[index]
        ranges.append((char, high))
        index += 1
    return None


def _match(tokens: tuple[_Token, ...], text: str) -> bool:
    """Whether ``tokens`` match all of ``text``.

    Simulates every alternative at once, so there is no exponential
    backtracking.  A state is ``(token index, inside a "dirs" component)``.
    """

    def close(states: set[tuple[int, bool]]) -> set[tuple[int, bool]]:
        # "star", "rest" and "dirs" may match nothing.
        for index, inside in tuple(states):
            while (
                not inside
                and index < len(tokens)
                and tokens[index].kind in ("star", "rest", "dirs")
            ):
                index += 1
                states.add((index, False))
        return states

    states = close({(0, False)})
    for char in text:
        following: set[tuple[int, bool]] = set()
        for index, _inside in states:
            if index == len(tokens):
                continue
            token = tokens[index]
            if token.kind == "dirs":
                following.add((index, True))
                if char == "/":
                    following.add((index, False))
            elif token.kind == "rest" or (token.kind == "star" and char != "/"):
                following.add((index, False))
            elif token.kind != "star" and token.accepts(char):
                following.add((index + 1, False))
        if not following:
            return False
        states = close(following)
    return (len(tokens), False) in states
