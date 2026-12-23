"""Deterministic ``.gitignore``-style rule matching for POSIX relative paths.

:func:`parse_rules` turns ``.gitignore`` text into :class:`IgnoreRule` objects
and :func:`evaluate` decides whether a repository-relative path is ignored.
The supported syntax follows git:

* blank lines and lines starting with ``#`` are skipped; ``\\#`` and ``\\!``
  escape a literal leading ``#`` or ``!``;
* unescaped trailing spaces are trimmed (``\\ `` keeps one);
* a leading ``!`` negates the rule and re-includes matching paths;
* a trailing ``/`` makes the rule match directories only;
* a ``/`` at the start or in the middle anchors the rule to the root,
  otherwise it matches at any depth;
* ``*`` and ``?`` never cross ``/``, ``[...]`` is a character class
  (``[!...]`` or ``[^...]`` negates it) and ``\\`` escapes the next character;
* a segment that is exactly ``**`` matches zero or more directories
  (``**/x``, ``a/**/b``) or, at the end, everything inside (``a/**``).

The last matching rule wins.  As in git, a path inside an ignored directory
stays ignored even if a later rule negates the path itself.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

_RECURSIVE = "**"
_ANY_DIRS = "(?:[^/]+/)*"
_FORBIDDEN_CHARS = ("\n", "\r", "\0")


class IgnoreRuleError(ValueError):
    """Raised for malformed rules, paths or arguments."""


@dataclass(frozen=True)
class IgnoreRule:
    """One parsed ignore rule.

    ``pattern`` is the source line after trailing-space trimming and
    ``line_number`` its 1-based position in the source.
    """

    pattern: str
    line_number: int
    negated: bool
    directory_only: bool
    anchored: bool
    regex: re.Pattern[str] = field(repr=False, compare=False)

    def matches(self, path: str, *, is_dir: bool = False) -> bool:
        """Return whether this rule matches ``path`` itself.

        Ancestors are not considered; use :func:`evaluate` for the full
        decision.  A trailing ``/`` on ``path`` also marks a directory.
        """
        normalized, is_dir = _normalize(path, is_dir)
        return self._matches_normalized(normalized, is_dir)

    def _matches_normalized(self, path: str, is_dir: bool) -> bool:
        if self.directory_only and not is_dir:
            return False
        return self.regex.fullmatch(path) is not None


@dataclass(frozen=True)
class IgnoreDecision:
    """The outcome of :func:`evaluate` for one path.

    ``rule`` is the last rule matching the path itself, or the rule that
    ignored one of its ancestor directories; ``None`` when neither exists.
    """

    path: str
    is_dir: bool
    ignored: bool
    rule: IgnoreRule | None


def normalize_path(path: str) -> str:
    """Return ``path`` as a normalized relative POSIX path without a trailing ``/``.

    Empty and ``.`` components are dropped.  Raises :class:`IgnoreRuleError`
    for non-strings, absolute paths, ``..`` components, control characters
    and paths that name the root itself.
    """
    if not isinstance(path, str):
        raise IgnoreRuleError(f"path must be a string, got {type(path).__name__}")
    if any(char in path for char in _FORBIDDEN_CHARS):
        raise IgnoreRuleError(f"path must not contain control characters: {path!r}")
    if path.startswith("/"):
        raise IgnoreRuleError(f"path must be relative: {path!r}")
    parts = [part for part in path.split("/") if part not in ("", ".")]
    if ".." in parts:
        raise IgnoreRuleError(f"path must not contain '..': {path!r}")
    if not parts:
        raise IgnoreRuleError(f"path must name a file or directory: {path!r}")
    return "/".join(parts)


def parse_rule(line: str, line_number: int = 1) -> IgnoreRule | None:
    """Parse one ``.gitignore`` line; return ``None`` for blanks and comments.

    Raises :class:`IgnoreRuleError` for non-string lines, embedded control
    characters, a dangling trailing backslash, empty ``//`` segments, rules
    without a pattern (such as ``!`` or ``/``) and invalid character classes.
    """
    if not isinstance(line, str):
        raise IgnoreRuleError(f"rule must be a string, got {type(line).__name__}")
    if isinstance(line_number, bool) or not isinstance(line_number, int) or line_number < 1:
        raise IgnoreRuleError(f"line_number must be a positive integer: {line_number!r}")
    if any(char in line for char in _FORBIDDEN_CHARS):
        raise IgnoreRuleError(f"line {line_number}: rule must be a single line")

    pattern = _trim_trailing_spaces(line)
    if not pattern or pattern.startswith("#"):
        return None
    if _ends_with_escape(pattern):
        raise IgnoreRuleError(f"line {line_number}: trailing backslash in {line!r}")

    body = pattern
    negated = body.startswith("!")
    if negated:
        body = body[1:]
    directory_only = body.endswith("/")
    if directory_only:
        body = body[:-1]
    anchored = "/" in body
    if body.startswith("/"):
        body = body[1:]
    if not body:
        raise IgnoreRuleError(f"line {line_number}: rule has no pattern: {line!r}")

    segments = body.split("/")
    if "" in segments:
        raise IgnoreRuleError(f"line {line_number}: empty path segment in {line!r}")
    if any(_ends_with_escape(segment) for segment in segments):
        raise IgnoreRuleError(f"line {line_number}: backslash before '/' in {line!r}")
    source = _translate(segments, anchored)
    try:
        regex = re.compile(source)
    except re.error as exc:
        raise IgnoreRuleError(f"line {line_number}: invalid pattern {line!r}: {exc}") from None
    return IgnoreRule(pattern, line_number, negated, directory_only, anchored, regex)


def parse_rules(source: str | Iterable[str]) -> tuple[IgnoreRule, ...]:
    """Parse ``.gitignore`` text or an iterable of lines into rules, in order.

    Text is split on ``\\n`` with a trailing ``\\r`` removed from each line,
    so CRLF input is accepted.  Line numbers count every line, including
    skipped blanks and comments.
    """
    if isinstance(source, str):
        lines: Iterable[str] = (line.removesuffix("\r") for line in source.split("\n"))
    else:
        try:
            lines = iter(source)
        except TypeError:
            raise IgnoreRuleError(
                f"rules source must be a string or an iterable of strings, "
                f"got {type(source).__name__}"
            ) from None
    rules = []
    for line_number, line in enumerate(lines, start=1):
        rule = parse_rule(line, line_number)
        if rule is not None:
            rules.append(rule)
    return tuple(rules)


def evaluate(
    rules: Sequence[IgnoreRule], path: str, *, is_dir: bool = False
) -> IgnoreDecision:
    """Decide whether ``path`` is ignored by ``rules``.

    Each ancestor directory is checked first, shallowest to deepest; if one
    is ignored, ``path`` is ignored by the same rule.  Otherwise the last rule
    matching ``path`` decides.  A trailing ``/`` on ``path`` marks a directory.
    """
    checked = _check_rules(rules)
    normalized, is_dir = _normalize(path, is_dir)
    parts = normalized.split("/")
    for depth in range(1, len(parts)):
        ancestor = "/".join(parts[:depth])
        rule = _last_match(checked, ancestor, True)
        if rule is not None and not rule.negated:
            return IgnoreDecision(normalized, is_dir, True, rule)
    rule = _last_match(checked, normalized, is_dir)
    ignored = rule is not None and not rule.negated
    return IgnoreDecision(normalized, is_dir, ignored, rule)


def is_ignored(rules: Sequence[IgnoreRule], path: str, *, is_dir: bool = False) -> bool:
    """Return whether ``path`` is ignored by ``rules``; see :func:`evaluate`."""
    return evaluate(rules, path, is_dir=is_dir).ignored


def filter_paths(rules: Sequence[IgnoreRule], paths: Iterable[str]) -> tuple[str, ...]:
    """Return the normalized paths that are *not* ignored, sorted and de-duplicated.

    A trailing ``/`` marks a directory and is preserved in the output.
    """
    if isinstance(paths, str):
        raise IgnoreRuleError("paths must be an iterable of strings, not a string")
    kept = set()
    for path in paths:
        decision = evaluate(rules, path)
        if not decision.ignored:
            kept.add(decision.path + "/" if decision.is_dir else decision.path)
    return tuple(sorted(kept))


def _normalize(path: str, is_dir: bool) -> tuple[str, bool]:
    if not isinstance(is_dir, bool):
        raise IgnoreRuleError(f"is_dir must be a bool, got {type(is_dir).__name__}")
    normalized = normalize_path(path)
    return normalized, is_dir or path.endswith("/")


def _check_rules(rules: Sequence[IgnoreRule]) -> tuple[IgnoreRule, ...]:
    if isinstance(rules, str):
        raise IgnoreRuleError("rules must be parsed with parse_rules(), not passed as text")
    try:
        checked = tuple(rules)
    except TypeError:
        raise IgnoreRuleError(
            f"rules must be a sequence of IgnoreRule, got {type(rules).__name__}"
        ) from None
    for rule in checked:
        if not isinstance(rule, IgnoreRule):
            raise IgnoreRuleError(f"expected IgnoreRule, got {type(rule).__name__}")
    return checked


def _last_match(rules: tuple[IgnoreRule, ...], path: str, is_dir: bool) -> IgnoreRule | None:
    for rule in reversed(rules):
        if rule._matches_normalized(path, is_dir):
            return rule
    return None


def _ends_with_escape(text: str) -> bool:
    backslashes = len(text) - len(text.rstrip("\\"))
    return backslashes % 2 == 1


def _trim_trailing_spaces(line: str) -> str:
    trimmed = line.rstrip(" ")
    if len(trimmed) < len(line) and _ends_with_escape(trimmed):
        trimmed += " "
    return trimmed


def _translate(segments: list[str], anchored: bool) -> str:
    pieces = [] if anchored else [_ANY_DIRS]
    last = len(segments) - 1
    for index, segment in enumerate(segments):
        if segment == _RECURSIVE:
            pieces.append(".+" if index == last else _ANY_DIRS)
        else:
            pieces.append(_translate_segment(segment))
            if index != last:
                pieces.append("/")
    return "".join(pieces)


def _translate_segment(segment: str) -> str:
    """Translate one pattern segment into a regex that never matches ``/``."""
    out = []
    index, size = 0, len(segment)
    while index < size:
        char = segment[index]
        if char == "\\":
            out.append(re.escape(segment[index + 1]))
            index += 2
        elif char == "*":
            out.append("[^/]*")
            while index < size and segment[index] == "*":
                index += 1
        elif char == "?":
            out.append("[^/]")
            index += 1
        elif char == "[":
            translated, index = _translate_class(segment, index)
            out.append(translated)
        else:
            out.append(re.escape(char))
            index += 1
    return "".join(out)


def _translate_class(segment: str, start: int) -> tuple[str, int]:
    """Translate the ``[...]`` class at ``start``; return the regex and next index.

    An unterminated ``[`` is a literal character.
    """
    index = start + 1
    negated = index < len(segment) and segment[index] in "!^"
    if negated:
        index += 1
    body = []
    first = True
    while index < len(segment):
        char = segment[index]
        if char == "]" and not first:
            prefix = "[^/" if negated else "(?!/)["
            return prefix + "".join(body) + "]", index + 1
        if char == "\\" and index + 1 < len(segment):
            index += 1
            char = segment[index]
            body.append("\\" + char if char in "\\]^[-" else re.escape(char))
        elif char == "-":
            body.append("-")
        else:
            body.append("\\" + char if char in "\\]^[" else char)
        first = False
        index += 1
    return re.escape("["), start + 1
