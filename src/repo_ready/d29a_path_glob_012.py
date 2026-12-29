"""POSIX-style path glob matching with ``**``, negation and traversal rejection.

Patterns are matched one path segment at a time.  ``*``, ``?`` and ``[...]``
never cross ``/``; a segment that is exactly ``**`` matches zero or more
segments.  Matching is case-sensitive.

Rules are evaluated in order and the last matching rule wins.  A rule that
starts with ``!`` is a negation: it removes paths matched by earlier positive
rules.  Paths are repository-relative POSIX paths; absolute paths and any
``..`` component are rejected with :class:`GlobError`.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import PurePosixPath, PureWindowsPath

_RECURSIVE = "**"
_NEGATION = "!"


class GlobError(ValueError):
    """Raised for malformed patterns, paths or rule records."""


@dataclass(frozen=True, order=True)
class GlobRule:
    """A single pattern rule.

    ``negated`` rules remove previously matched paths when they match.
    """

    pattern: str
    negated: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.pattern, str):
            raise GlobError(f"pattern must be a string, got {type(self.pattern).__name__}")
        if not isinstance(self.negated, bool):
            raise GlobError("negated must be a bool")
        text = self.pattern.strip()
        if not text:
            raise GlobError("pattern must be a non-empty string")
        if "\x00" in text:
            raise GlobError("pattern must not contain NUL characters")
        if "\\" in text:
            raise GlobError(f"pattern must use '/' separators: {self.pattern!r}")
        if PurePosixPath(text).is_absolute() or PureWindowsPath(text).drive:
            raise GlobError(f"pattern must be repository-relative: {self.pattern!r}")
        segments = [part for part in text.split("/") if part not in ("", ".")]
        if not segments:
            raise GlobError(f"pattern has no path segments: {self.pattern!r}")
        if ".." in segments:
            raise GlobError(f"pattern must not contain '..': {self.pattern!r}")
        object.__setattr__(self, "pattern", "/".join(segments))


def parse_rule(text: str) -> GlobRule:
    """Parse ``text`` into a :class:`GlobRule`; a leading ``!`` negates it."""
    if not isinstance(text, str):
        raise GlobError(f"rule must be a string, got {type(text).__name__}")
    stripped = text.strip()
    if stripped.startswith(_NEGATION):
        return GlobRule(stripped[len(_NEGATION):], negated=True)
    return GlobRule(stripped, negated=False)


def normalize_path(path: str) -> str:
    """Return ``path`` as a normalized repository-relative POSIX path.

    Backslashes become ``/``; ``.`` and empty components are dropped.  Raises
    :class:`GlobError` for non-strings, empty strings, absolute paths and
    ``..`` components.
    """
    if not isinstance(path, str):
        raise GlobError(f"path must be a string, got {type(path).__name__}")
    text = path.strip().replace("\\", "/")
    if not text:
        raise GlobError("path must be a non-empty string")
    if PurePosixPath(text).is_absolute() or PureWindowsPath(text).drive:
        raise GlobError(f"path must be repository-relative: {path!r}")
    parts = [part for part in text.split("/") if part not in ("", ".")]
    if ".." in parts:
        raise GlobError(f"path must not escape the repository: {path!r}")
    if not parts:
        raise GlobError(f"path must name a file or directory: {path!r}")
    return "/".join(parts)


def match_pattern(pattern: str, path: str) -> bool:
    """Return whether ``path`` matches ``pattern`` (POSIX glob, ``**`` aware)."""
    pattern_parts = _pattern_parts(pattern)
    path_parts = tuple(normalize_path(path).split("/"))
    return _match(pattern_parts, path_parts)


def match_rules(rules: Iterable[GlobRule | str], path: str) -> bool:
    """Return whether ``path`` is selected by the ordered ``rules``.

    Each rule is a :class:`GlobRule` or a string accepted by :func:`parse_rule`.
    Rules are applied in order; the last matching rule decides.  A path
    matched by no rule, or whose last matching rule is negated, is not
    selected.
    """
    normalized = normalize_path(path)
    selected = False
    for rule in _coerce_rules(rules):
        if match_pattern(rule.pattern, normalized):
            selected = not rule.negated
    return selected


def filter_paths(rules: Iterable[GlobRule | str], paths: Iterable[str]) -> tuple[str, ...]:
    """Return the normalized, de-duplicated, sorted paths selected by ``rules``.

    The result is deterministic: it is independent of input order.
    """
    rule_list = _coerce_rules(rules)
    selected: set[str] = set()
    for raw in paths:
        normalized = normalize_path(raw)
        if match_rules(rule_list, normalized):
            selected.add(normalized)
    return tuple(sorted(selected))


def _coerce_rules(rules: Iterable[GlobRule | str]) -> tuple[GlobRule, ...]:
    if isinstance(rules, (str, bytes)):
        raise GlobError("rules must be an iterable of rules, not a string")
    result: list[GlobRule] = []
    for rule in rules:
        if isinstance(rule, GlobRule):
            result.append(rule)
        elif isinstance(rule, str):
            result.append(parse_rule(rule))
        else:
            raise GlobError(f"rule must be a GlobRule or string, got {type(rule).__name__}")
    return tuple(result)


def _pattern_parts(pattern: str) -> tuple[str, ...]:
    if not isinstance(pattern, str):
        raise GlobError(f"pattern must be a string, got {type(pattern).__name__}")
    return tuple(GlobRule(pattern).pattern.split("/"))


def _match(pattern: tuple[str, ...], path: tuple[str, ...]) -> bool:
    """Match segment tuples; ``**`` consumes zero or more path segments."""
    if not pattern:
        return not path
    head = pattern[0]
    if head == _RECURSIVE:
        return any(_match(pattern[1:], path[k:]) for k in range(len(path) + 1))
    if not path:
        return False
    if not fnmatchcase(path[0], head):
        return False
    return _match(pattern[1:], path[1:])
