"""Deterministic ``.gitignore``-style rule evaluation for POSIX relative paths.

:func:`parse_rules` turns ``.gitignore`` text into :class:`IgnoreRule` objects
and :func:`match_path` decides whether a repository-relative path is ignored,
reporting the rule that made the decision.

Supported syntax follows git:

* blank lines and lines starting with ``#`` are skipped; ``\\#`` and ``\\!``
  escape a leading ``#`` or ``!``; unescaped trailing spaces are trimmed;
* a leading ``!`` negates the rule and re-includes matching paths;
* a trailing ``/`` makes the rule match directories only;
* a pattern containing ``/`` anywhere but its end is anchored to the root,
  otherwise it matches a name at any depth;
* ``*`` and ``?`` never cross ``/``, ``[...]`` (``[!...]`` / ``[^...]``
  negated) matches one character, ``\\`` escapes the next character;
* a ``**`` segment matches zero or more directories (``**/x``, ``a/**/b``) or
  everything inside a directory (``a/**``); ``**`` inside a segment acts as
  ``*``.

The last matching rule wins, and, as in git, a path can never be re-included
once one of its parent directories is ignored.  Malformed rules or paths raise
:class:`IgnoreRuleError`.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

_RECURSIVE = "**"
_ANY_DIRS = "(?:[^/]+/)*"


class IgnoreRuleError(ValueError):
    """Raised for malformed ignore rules, paths, or arguments."""


@dataclass(frozen=True)
class IgnoreRule:
    """One parsed ignore rule.

    ``pattern`` is the glob body without the ``!`` prefix, the leading root
    ``/`` and the trailing directory ``/``.  ``line_number`` is 1-based and is
    ``0`` for rules parsed outside a file.  Build rules with :func:`parse_rule`
    or :func:`parse_rules`.
    """

    source: str
    pattern: str
    negated: bool
    directory_only: bool
    anchored: bool
    line_number: int
    regex: re.Pattern[str] = field(repr=False, compare=False)

    def matches(self, path: str, *, is_dir: bool) -> bool:
        """Return whether this rule's pattern matches ``path`` (ignoring negation)."""
        if self.directory_only and not is_dir:
            return False
        return self.regex.fullmatch(path) is not None


@dataclass(frozen=True)
class IgnoreDecision:
    """Outcome of evaluating one path.

    ``rule`` is the rule that decided the outcome (``None`` when no rule
    matched) and ``matched_path`` is the path or parent directory it matched.
    """

    path: str
    ignored: bool
    rule: IgnoreRule | None
    matched_path: str | None


def parse_rule(line: str, line_number: int = 0) -> IgnoreRule | None:
    """Parse one ``.gitignore`` line; return ``None`` for blanks and comments."""
    if not isinstance(line, str):
        raise IgnoreRuleError(f"rule must be a string, got {type(line).__name__}")
    if isinstance(line_number, bool) or not isinstance(line_number, int) or line_number < 0:
        raise IgnoreRuleError("line_number must be a non-negative integer")
    source = line.rstrip("\r\n")
    if "\n" in source or "\r" in source:
        raise IgnoreRuleError("rule must be a single line")

    text = _trim_trailing_spaces(source)
    if not text or text.startswith("#"):
        return None

    negated = text.startswith("!")
    if negated:
        text = text[1:]
    elif text.startswith("\\!") or text.startswith("\\#"):
        text = text[1:]

    directory_only = text.endswith("/")
    if directory_only:
        text = text[:-1]
    anchored = "/" in text
    if text.startswith("/"):
        text = text[1:]
    if not text:
        raise IgnoreRuleError(f"rule {source!r} has an empty pattern")

    regex = re.compile(_translate(text, anchored=anchored, source=source))
    return IgnoreRule(
        source=source,
        pattern=text,
        negated=negated,
        directory_only=directory_only,
        anchored=anchored,
        line_number=line_number,
        regex=regex,
    )


def parse_rules(text: str | Iterable[str]) -> tuple[IgnoreRule, ...]:
    """Parse ``.gitignore`` content given as one string or an iterable of lines."""
    if isinstance(text, str):
        lines: Iterable[str] = text.splitlines()
    elif isinstance(text, Iterable):
        lines = text
    else:
        raise IgnoreRuleError(
            f"rules must be a string or an iterable of strings, got {type(text).__name__}"
        )
    rules = []
    for number, line in enumerate(lines, start=1):
        rule = parse_rule(line, number)
        if rule is not None:
            rules.append(rule)
    return tuple(rules)


def match_path(path: str, rules: Sequence[IgnoreRule], *, is_dir: bool = False) -> IgnoreDecision:
    """Evaluate ``path`` against ``rules`` and explain the decision.

    A trailing ``/`` on ``path`` marks it as a directory, like ``is_dir=True``.
    """
    normalized, is_dir = _normalize_path(path, is_dir)
    checked_rules = _check_rules(rules)

    segments = normalized.split("/")
    for depth in range(1, len(segments)):
        parent = "/".join(segments[:depth])
        rule = _last_match(parent, checked_rules, is_dir=True)
        if rule is not None and not rule.negated:
            return IgnoreDecision(normalized, True, rule, parent)

    rule = _last_match(normalized, checked_rules, is_dir=is_dir)
    if rule is None:
        return IgnoreDecision(normalized, False, None, None)
    return IgnoreDecision(normalized, not rule.negated, rule, normalized)


def is_ignored(path: str, rules: Sequence[IgnoreRule], *, is_dir: bool = False) -> bool:
    """Return whether ``path`` is ignored by ``rules``."""
    return match_path(path, rules, is_dir=is_dir).ignored


def filter_paths(paths: Iterable[str], rules: Sequence[IgnoreRule]) -> tuple[str, ...]:
    """Return the sorted, de-duplicated paths that ``rules`` do not ignore.

    Paths ending in ``/`` are treated as directories and keep their slash.
    """
    if isinstance(paths, str) or not isinstance(paths, Iterable):
        raise IgnoreRuleError("paths must be an iterable of path strings")
    checked_rules = _check_rules(rules)
    kept = {path for path in paths if not is_ignored(path, checked_rules)}
    return tuple(sorted(kept))


def _trim_trailing_spaces(text: str) -> str:
    end = len(text)
    while end > 0 and text[end - 1] == " ":
        backslashes = 0
        while end - 2 - backslashes >= 0 and text[end - 2 - backslashes] == "\\":
            backslashes += 1
        if backslashes % 2 == 1:
            break
        end -= 1
    return text[:end]


def _translate(pattern: str, *, anchored: bool, source: str) -> str:
    segments = pattern.split("/")
    if any(not segment for segment in segments):
        raise IgnoreRuleError(f"rule {source!r} contains an empty path segment")
    parts = [] if anchored else [_ANY_DIRS]
    last = len(segments) - 1
    for index, segment in enumerate(segments):
        if segment == _RECURSIVE:
            parts.append(".+" if index == last else _ANY_DIRS)
            continue
        parts.append(_translate_segment(segment, source))
        if index != last:
            parts.append("/")
    return "".join(parts)


def _translate_segment(segment: str, source: str) -> str:
    out = []
    index = 0
    while index < len(segment):
        char = segment[index]
        if char == "\\":
            if index + 1 == len(segment):
                raise IgnoreRuleError(f"rule {source!r} ends with a dangling escape")
            out.append(re.escape(segment[index + 1]))
            index += 2
        elif char == "*":
            while index < len(segment) and segment[index] == "*":
                index += 1
            out.append("[^/]*")
        elif char == "?":
            out.append("[^/]")
            index += 1
        elif char == "[":
            char_class, index = _translate_class(segment, index, source)
            out.append(char_class)
        else:
            out.append(re.escape(char))
            index += 1
    return "".join(out)


def _translate_class(segment: str, start: int, source: str) -> tuple[str, int]:
    index = start + 1
    negated = index < len(segment) and segment[index] in "!^"
    if negated:
        index += 1
    members = []
    first = True
    while index < len(segment):
        char = segment[index]
        if char == "]" and not first:
            body = "".join(members)
            if negated:
                return f"[^/{body}]", index + 1
            return f"(?!/)[{body}]", index + 1
        if char == "\\":
            if index + 1 == len(segment):
                raise IgnoreRuleError(f"rule {source!r} ends with a dangling escape")
            members.append(re.escape(segment[index + 1]))
            index += 2
        else:
            members.append("-" if char == "-" else re.escape(char))
            index += 1
        first = False
    raise IgnoreRuleError(f"rule {source!r} has an unterminated character class")


def _normalize_path(path: str, is_dir: bool) -> tuple[str, bool]:
    if not isinstance(path, str):
        raise IgnoreRuleError(f"path must be a string, got {type(path).__name__}")
    if not isinstance(is_dir, bool):
        raise IgnoreRuleError("is_dir must be a bool")
    if not path:
        raise IgnoreRuleError("path must be non-empty")
    if path.startswith("/"):
        raise IgnoreRuleError(f"path {path!r} must be relative")
    if "\\" in path or "\0" in path:
        raise IgnoreRuleError(f"path {path!r} must be a POSIX path")
    if path.endswith("/"):
        path = path[:-1]
        is_dir = True
    segments = path.split("/")
    if any(segment in ("", ".", "..") for segment in segments):
        raise IgnoreRuleError(f"path {path!r} contains an empty, '.' or '..' segment")
    return path, is_dir


def _check_rules(rules: Sequence[IgnoreRule]) -> tuple[IgnoreRule, ...]:
    if isinstance(rules, str) or not isinstance(rules, Iterable):
        raise IgnoreRuleError("rules must be a sequence of IgnoreRule objects")
    checked = tuple(rules)
    for rule in checked:
        if not isinstance(rule, IgnoreRule):
            raise IgnoreRuleError("rules must contain only IgnoreRule objects")
    return checked


def _last_match(path: str, rules: tuple[IgnoreRule, ...], *, is_dir: bool) -> IgnoreRule | None:
    for rule in reversed(rules):
        if rule.matches(path, is_dir=is_dir):
            return rule
    return None
