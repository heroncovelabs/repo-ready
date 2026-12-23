"""Evaluate ``.gitignore``-style rules against POSIX relative paths.

Rules follow the ``gitignore(5)`` pattern format:

* Blank lines and lines starting with ``#`` are skipped; ``\\#`` and ``\\!``
  start a pattern with a literal ``#`` or ``!``.
* Trailing spaces are dropped unless escaped with a backslash.
* A leading ``!`` negates the rule, re-including paths an earlier rule ignored.
* A trailing ``/`` makes the rule match directories only.
* A pattern containing a ``/`` (other than a trailing one) is anchored to the
  root; otherwise it matches a name at any depth.
* ``*`` and ``?`` never cross ``/``; ``[...]`` is a character class (``!`` or
  ``^`` negates it).  A leading ``**/`` matches in every directory, a trailing
  ``/**`` matches everything inside, and ``/**/`` matches zero or more
  directories.

The last matching rule wins, and a path inside an ignored directory stays
ignored: a negation cannot re-include it, exactly as in git.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

_RECURSIVE = "**"
_ANY_DIRS = "(?:[^/]+/)*"
_ANY_CONTENT = "[^/]+(?:/[^/]+)*"


class IgnoreRuleError(ValueError):
    """Raised for malformed rules or paths."""


@dataclass(frozen=True)
class IgnoreRule:
    """A parsed ignore rule; build instances with :func:`parse_rule`."""

    pattern: str
    negated: bool
    directory_only: bool
    anchored: bool
    line_number: int
    _regex: re.Pattern[str] = field(repr=False, compare=False)

    def matches(self, path: str, *, is_dir: bool = False) -> bool:
        """Return whether this rule matches ``path`` (ignoring negation)."""
        if self.directory_only and not is_dir:
            return False
        return self._regex.fullmatch(path) is not None


@dataclass(frozen=True)
class MatchResult:
    """The decision for one path and the rule that made it, if any."""

    path: str
    ignored: bool
    rule: IgnoreRule | None


def parse_rule(line: str, line_number: int = 1) -> IgnoreRule | None:
    """Parse one rule line; return ``None`` for blank lines and comments."""
    if not isinstance(line, str):
        raise TypeError(f"rule line must be a string, got {type(line).__name__}")
    if isinstance(line_number, bool) or not isinstance(line_number, int) or line_number < 1:
        raise IgnoreRuleError(f"line_number must be a positive integer, got {line_number!r}")
    if any(char in line for char in "\n\r\0"):
        raise IgnoreRuleError(f"line {line_number}: rule must be a single line without NUL")

    text = _strip_trailing_spaces(line)
    if not text or text.startswith("#"):
        return None

    negated = text.startswith("!")
    body = text[1:] if negated else text
    directory_only = body.endswith("/")
    if directory_only:
        body = body[:-1]
    anchored = "/" in body
    body = body.removeprefix("/")

    if not body:
        raise IgnoreRuleError(f"line {line_number}: rule {line!r} has an empty pattern")
    if "" in body.split("/"):
        raise IgnoreRuleError(f"line {line_number}: rule {line!r} has an empty path segment")

    regex = _compile(body, anchored=anchored, line_number=line_number)
    return IgnoreRule(
        pattern=text,
        negated=negated,
        directory_only=directory_only,
        anchored=anchored,
        line_number=line_number,
        _regex=regex,
    )


def parse_rules(source: str | Iterable[str]) -> tuple[IgnoreRule, ...]:
    """Parse a whole ignore file (text or lines) into rules, in file order."""
    if isinstance(source, str):
        lines: Iterable[str] = source.splitlines()
    elif isinstance(source, Iterable):
        lines = source
    else:
        raise TypeError(f"source must be a string or iterable of strings, got {type(source).__name__}")
    rules = (parse_rule(line, number) for number, line in enumerate(lines, start=1))
    return tuple(rule for rule in rules if rule is not None)


def evaluate(path: str, rules: Iterable[IgnoreRule], *, is_dir: bool = False) -> MatchResult:
    """Decide whether ``path`` is ignored by ``rules``.

    A trailing ``/`` on ``path`` marks it as a directory, as does ``is_dir``.
    """
    normalized, trailing_slash = _normalize_path(path)
    rule_list = _check_rules(rules)
    segments = normalized.split("/")
    for depth in range(1, len(segments)):
        ancestor = "/".join(segments[:depth])
        rule = _last_match(ancestor, rule_list, is_dir=True)
        if rule is not None and not rule.negated:
            return MatchResult(path=normalized, ignored=True, rule=rule)
    rule = _last_match(normalized, rule_list, is_dir=is_dir or trailing_slash)
    ignored = rule is not None and not rule.negated
    return MatchResult(path=normalized, ignored=ignored, rule=rule)


def is_ignored(path: str, rules: Iterable[IgnoreRule], *, is_dir: bool = False) -> bool:
    """Return whether ``path`` is ignored by ``rules``."""
    return evaluate(path, rules, is_dir=is_dir).ignored


def partition_paths(
    paths: Iterable[str], rules: Iterable[IgnoreRule]
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Split ``paths`` into sorted, de-duplicated ``(included, ignored)`` tuples.

    Paths ending in ``/`` are treated as directories and keep their slash.
    """
    if isinstance(paths, str) or not isinstance(paths, Iterable):
        raise TypeError("paths must be an iterable of strings")
    rule_list = _check_rules(rules)
    included: set[str] = set()
    ignored: set[str] = set()
    for path in paths:
        result = evaluate(path, rule_list)
        display = result.path + "/" if path.endswith("/") else result.path
        (ignored if result.ignored else included).add(display)
    return tuple(sorted(included)), tuple(sorted(ignored))


def _strip_trailing_spaces(line: str) -> str:
    stripped = line.rstrip(" ")
    if stripped != line:
        backslashes = len(stripped) - len(stripped.rstrip("\\"))
        if backslashes % 2 == 1:
            stripped += " "
    return stripped


def _normalize_path(path: str) -> tuple[str, bool]:
    if not isinstance(path, str):
        raise TypeError(f"path must be a string, got {type(path).__name__}")
    if not path:
        raise IgnoreRuleError("path must be non-empty")
    if "\0" in path or "\\" in path:
        raise IgnoreRuleError(f"path {path!r} must be a POSIX path without backslashes or NUL")
    if path.startswith("/"):
        raise IgnoreRuleError(f"path {path!r} must be relative")
    trailing_slash = path.endswith("/")
    normalized = path[:-1] if trailing_slash else path
    for segment in normalized.split("/"):
        if segment in ("", ".", ".."):
            raise IgnoreRuleError(f"path {path!r} has an empty, '.' or '..' segment")
    return normalized, trailing_slash


def _check_rules(rules: Iterable[IgnoreRule]) -> list[IgnoreRule]:
    if isinstance(rules, str) or not isinstance(rules, Iterable):
        raise TypeError("rules must be an iterable of IgnoreRule; use parse_rules() for text")
    rule_list = list(rules)
    for rule in rule_list:
        if not isinstance(rule, IgnoreRule):
            raise TypeError(f"rules must contain IgnoreRule objects, got {type(rule).__name__}")
    return rule_list


def _last_match(path: str, rules: list[IgnoreRule], *, is_dir: bool) -> IgnoreRule | None:
    for rule in reversed(rules):
        if rule.matches(path, is_dir=is_dir):
            return rule
    return None


def _compile(body: str, *, anchored: bool, line_number: int) -> re.Pattern[str]:
    segments = body.split("/")
    parts = [] if anchored else [_ANY_DIRS]
    for index, segment in enumerate(segments):
        last = index == len(segments) - 1
        if segment == _RECURSIVE:
            parts.append(_ANY_CONTENT if last else _ANY_DIRS)
        else:
            parts.append(_translate_segment(segment, line_number))
            if not last:
                parts.append("/")
    try:
        return re.compile("".join(parts))
    except re.error as exc:
        raise IgnoreRuleError(f"line {line_number}: invalid pattern {body!r}: {exc}") from exc


def _translate_segment(segment: str, line_number: int) -> str:
    out: list[str] = []
    index = 0
    while index < len(segment):
        char = segment[index]
        if char == "*":
            while index + 1 < len(segment) and segment[index + 1] == "*":
                index += 1
            out.append("[^/]*")
        elif char == "?":
            out.append("[^/]")
        elif char == "[":
            bracket = _translate_bracket(segment, index)
            if bracket is None:
                out.append(re.escape(char))
            else:
                regex, index = bracket
                out.append(regex)
        elif char == "\\":
            if index + 1 == len(segment):
                raise IgnoreRuleError(f"line {line_number}: pattern ends with a lone backslash")
            index += 1
            out.append(re.escape(segment[index]))
        else:
            out.append(re.escape(char))
        index += 1
    return "".join(out)


def _translate_bracket(segment: str, start: int) -> tuple[str, int] | None:
    """Translate ``[...]`` at ``start``; return the regex and closing index."""
    index = start + 1
    negate = index < len(segment) and segment[index] in "!^"
    if negate:
        index += 1
    items: list[tuple[str, bool]] = []
    while index < len(segment):
        char = segment[index]
        if char == "]" and items:
            break
        escaped = char == "\\" and index + 1 < len(segment)
        if escaped:
            index += 1
            char = segment[index]
        items.append((char, escaped))
        index += 1
    else:
        return None

    body = []
    for position, (char, escaped) in enumerate(items):
        is_range = char == "-" and not escaped and 0 < position < len(items) - 1
        body.append("-" if is_range else re.escape(char))
    return f"(?!/)[{'^' if negate else ''}{''.join(body)}]", index
