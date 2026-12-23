"""Evaluate ``.gitignore``-style rules against POSIX relative paths.

Rules follow the usual ``.gitignore`` semantics:

- blank lines and lines starting with ``#`` are skipped; ``\\#`` and ``\\!`` are literals;
- a leading ``!`` negates the rule, and the last matching rule wins;
- a trailing ``/`` makes the rule match directories only;
- a pattern containing ``/`` (after dropping a leading and trailing ``/``) is anchored
  to the root, otherwise it matches the final path segment at any depth;
- ``*`` and ``?`` never match ``/``; ``**`` as a whole segment matches across directories;
- a file below an ignored directory is ignored, even if a later negation names it.

Only the Python standard library is used and results are fully deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = ["IgnoreRule", "compile_rules", "is_ignored", "parse_rule", "validate_relative_path"]


@dataclass(frozen=True)
class IgnoreRule:
    """A compiled ``.gitignore`` line."""

    source: str
    negated: bool
    dir_only: bool
    anchored: bool
    regex: re.Pattern[str]

    def matches(self, path: str, is_dir: bool) -> bool:
        if self.dir_only and not is_dir:
            return False
        return self.regex.fullmatch(path) is not None


def _translate_class(body: str, start: int) -> tuple[str, int]:
    """Translate a bracket expression starting at ``body[start] == '['``.

    Returns the regex fragment and the index just past the closing ``]``.
    """
    i = start + 1
    negated = i < len(body) and body[i] in "!^"
    if negated:
        i += 1
    items: list[str] = []
    first = True
    while True:
        if i >= len(body):
            raise ValueError(f"unterminated bracket expression in pattern: {body!r}")
        c = body[i]
        if c == "]" and not first:
            break
        first = False
        if c == "\\":
            if i + 1 >= len(body):
                raise ValueError(f"trailing backslash in pattern: {body!r}")
            items.append(re.escape(body[i + 1]))
            i += 2
            continue
        items.append("\\" + c if c in "^[]" else c)
        i += 1
    if negated:
        return "[^/" + "".join(items) + "]", i + 1
    return "[" + "".join(items) + "]", i + 1


def _translate(body: str) -> str:
    """Translate a ``.gitignore`` glob body (no leading/trailing ``/``) to a regex."""
    out: list[str] = []
    i = 0
    n = len(body)
    while i < n:
        c = body[i]
        if c == "*":
            if body.startswith("**", i):
                at_segment_start = i == 0 or body[i - 1] == "/"
                j = i + 2
                if at_segment_start and j < n and body[j] == "/":
                    out.append("(?:.*/)?")
                    i = j + 1
                    continue
                if at_segment_start and j == n:
                    out.append(".*")
                    i = j
                    continue
                out.append("[^/]*")
                i = j
                continue
            out.append("[^/]*")
            i += 1
        elif c == "?":
            out.append("[^/]")
            i += 1
        elif c == "[":
            fragment, i = _translate_class(body, i)
            out.append(fragment)
        elif c == "\\":
            if i + 1 >= n:
                raise ValueError(f"trailing backslash in pattern: {body!r}")
            out.append(re.escape(body[i + 1]))
            i += 2
        else:
            out.append(re.escape(c))
            i += 1
    return "".join(out)


def parse_rule(line: str) -> IgnoreRule | None:
    """Compile one ``.gitignore`` line.

    Returns ``None`` for blank lines and comments. Raises ``TypeError`` for a
    non-string line and ``ValueError`` for a malformed pattern.
    """
    if not isinstance(line, str):
        raise TypeError(f"ignore rule must be a str, not {type(line).__name__}")
    text = line.rstrip("\r\n")
    if not text.endswith("\\ "):
        text = text.rstrip(" ")
    if not text or text.startswith("#"):
        return None

    negated = text.startswith("!")
    if negated:
        text = text[1:]
    dir_only = text.endswith("/")
    if dir_only:
        text = text[:-1]
    anchored = "/" in text
    body = text.lstrip("/")
    if not body:
        raise ValueError(f"ignore rule has an empty pattern: {line!r}")
    if "//" in body or body.endswith("/"):
        raise ValueError(f"ignore rule has empty path segments: {line!r}")

    prefix = "" if anchored else "(?:.*/)?"
    regex = re.compile(prefix + _translate(body))
    return IgnoreRule(source=line, negated=negated, dir_only=dir_only, anchored=anchored, regex=regex)


def compile_rules(lines: Iterable[str]) -> tuple[IgnoreRule, ...]:
    """Compile every rule line, skipping blanks and comments, in order."""
    rules: list[IgnoreRule] = []
    for line in lines:
        rule = parse_rule(line)
        if rule is not None:
            rules.append(rule)
    return tuple(rules)


def validate_relative_path(path: str) -> str:
    """Return ``path`` if it is a non-empty POSIX relative path, else raise.

    Raises ``TypeError`` for a non-string and ``ValueError`` for an absolute path,
    empty segments, ``.``/``..`` segments or a trailing slash.
    """
    if not isinstance(path, str):
        raise TypeError(f"path must be a str, not {type(path).__name__}")
    if not path:
        raise ValueError("path must not be empty")
    if path.startswith("/"):
        raise ValueError(f"path must be relative: {path!r}")
    if path.endswith("/"):
        raise ValueError(f"path must not end with '/': {path!r}")
    for segment in path.split("/"):
        if segment in ("", ".", ".."):
            raise ValueError(f"path has an invalid segment: {path!r}")
    return path


def _decide(rules: Iterable[IgnoreRule], path: str, is_dir: bool) -> bool:
    ignored = False
    for rule in rules:
        if rule.matches(path, is_dir):
            ignored = not rule.negated
    return ignored


def is_ignored(rules: Iterable[IgnoreRule], path: str, is_dir: bool = False) -> bool:
    """Return whether ``path`` (POSIX, relative to the root) is ignored.

    Any ancestor directory that is ignored makes the path ignored, so a later
    negation cannot re-include files inside an excluded directory.
    """
    if not isinstance(is_dir, bool):
        raise TypeError(f"is_dir must be a bool, not {type(is_dir).__name__}")
    validate_relative_path(path)
    compiled = tuple(rules)
    segments = path.split("/")
    for depth in range(1, len(segments)):
        if _decide(compiled, "/".join(segments[:depth]), True):
            return True
    return _decide(compiled, path, is_dir)
