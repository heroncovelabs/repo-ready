"""POSIX glob matching for repository-relative paths (variant d28f-112).

Patterns and paths are plain ``str`` values using ``/`` as separator.

Matching rules:

* A pattern and a path are split on ``/`` and compared segment by segment.
  ``*``, ``?`` and ``[...]`` never cross a ``/``.
* A segment that is exactly ``**`` matches zero or more whole path segments.
* Wildcards never match a leading ``.`` (POSIX hidden-file rule). A name that
  starts with ``.`` is only matched by a pattern segment that itself starts
  with a literal ``.``; this also keeps ``**`` out of hidden directories.
* Matching is case-sensitive.

Rules (gitignore-style negation): a rule written as ``!pattern`` is a negated
rule. A path is selected when the *last* rule that matches it is positive, so
later negations re-include and later positives re-select.

Malformed patterns and paths raise :class:`PathGlobError`. Paths that are
absolute, empty, contain empty or ``.``/``..`` segments, or contain NUL are
rejected, so ``..`` traversal can never reach a match.

Results are always sorted by plain code-point order and de-duplicated, so the
output is deterministic regardless of input order.

Standard library only.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
from functools import lru_cache

__all__ = [
    "GlobRule",
    "PathGlobError",
    "compile_pattern",
    "match_path",
    "normalize_path",
    "parse_rule",
    "select_paths",
]

_RECURSIVE = "**"
_WILDCARD_START = frozenset("*?[")


class PathGlobError(ValueError):
    """Raised for malformed patterns, rules, or paths."""


@dataclass(frozen=True)
class GlobRule:
    """One selection rule: a glob ``pattern`` and whether it is ``negated``."""

    pattern: str
    negated: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.negated, bool):
            raise PathGlobError("negated must be a bool")
        compile_pattern(self.pattern)


def _check_text(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise PathGlobError(f"{what} must be a str, got {type(value).__name__}")
    if not value:
        raise PathGlobError(f"{what} must not be empty")
    if "\x00" in value:
        raise PathGlobError(f"{what} must not contain NUL characters")
    return value


def _check_segments(text: str, what: str) -> tuple[str, ...]:
    if text.startswith("/"):
        raise PathGlobError(f"{what} must be relative, got {text!r}")
    segments = tuple(text.split("/"))
    for segment in segments:
        if segment == "":
            raise PathGlobError(f"{what} has an empty segment: {text!r}")
        if segment in (".", ".."):
            raise PathGlobError(f"{what} must not contain {segment!r} segments: {text!r}")
    return segments


def compile_pattern(pattern: object) -> tuple[str, ...]:
    """Validate ``pattern`` and return its segments.

    Raises :class:`PathGlobError` for non-str or empty values, absolute
    patterns, empty or ``.``/``..`` segments, ``**`` used inside a segment,
    and unclosed ``[`` classes.
    """
    text = _check_text(pattern, "pattern")
    segments = _check_segments(text, "pattern")
    for segment in segments:
        if _RECURSIVE in segment and segment != _RECURSIVE:
            raise PathGlobError(f"'**' must be a whole segment: {text!r}")
        if "[" in segment and "]" not in segment[segment.index("[") + 1 :]:
            raise PathGlobError(f"unclosed '[' in pattern: {text!r}")
    return segments


def normalize_path(path: object) -> str:
    """Validate a repository-relative path and return it unchanged.

    Raises :class:`PathGlobError` for non-str, empty, absolute, NUL-containing
    paths, and for paths with empty, ``.`` or ``..`` segments (traversal).
    """
    text = _check_text(path, "path")
    _check_segments(text, "path")
    return text


def parse_rule(text: object) -> GlobRule:
    """Parse ``"pattern"`` or ``"!pattern"`` into a :class:`GlobRule`."""
    raw = _check_text(text, "rule")
    if raw.startswith("!"):
        return GlobRule(pattern=raw[1:], negated=True)
    return GlobRule(pattern=raw, negated=False)


def _segment_matches(pattern: str, name: str) -> bool:
    if name.startswith(".") and pattern[0] in _WILDCARD_START:
        return False
    return fnmatchcase(name, pattern)


@lru_cache(maxsize=4096)
def _match_segments(pattern: tuple[str, ...], path: tuple[str, ...]) -> bool:
    if not pattern:
        return not path
    head = pattern[0]
    if head == _RECURSIVE:
        if _match_segments(pattern[1:], path):
            return True
        return bool(path) and not path[0].startswith(".") and _match_segments(pattern, path[1:])
    if not path:
        return False
    if not _segment_matches(head, path[0]):
        return False
    return _match_segments(pattern[1:], path[1:])


def match_path(pattern: str, path: str) -> bool:
    """Return True if the glob ``pattern`` matches the whole ``path``."""
    pattern_segments = compile_pattern(pattern)
    path_segments = _check_segments(normalize_path(path), "path")
    return _match_segments(pattern_segments, path_segments)


def _coerce_rules(rules: object) -> tuple[GlobRule, ...]:
    if isinstance(rules, (str, bytes)) or not isinstance(rules, (list, tuple)):
        raise PathGlobError("rules must be a list or tuple of str or GlobRule")
    coerced: list[GlobRule] = []
    for item in rules:
        if isinstance(item, GlobRule):
            coerced.append(item)
        elif isinstance(item, str):
            coerced.append(parse_rule(item))
        else:
            raise PathGlobError(f"rule must be a str or GlobRule, got {type(item).__name__}")
    return tuple(coerced)


def _coerce_paths(paths: object) -> tuple[str, ...]:
    if isinstance(paths, (str, bytes)) or not isinstance(paths, (list, tuple, set, frozenset)):
        raise PathGlobError("paths must be a list, tuple, set or frozenset of str")
    return tuple(sorted({normalize_path(path) for path in paths}))


def select_paths(
    rules: Sequence[str | GlobRule],
    paths: Collection[str],
) -> tuple[str, ...]:
    """Return the sorted, de-duplicated ``paths`` selected by ``rules``.

    Rules are evaluated in order; the last matching rule decides. A path
    matched by no rule is not selected. An empty ``rules`` list selects
    nothing, and an empty ``paths`` list returns an empty tuple.
    """
    compiled = _coerce_rules(rules)
    selected: list[str] = []
    for path in _coerce_paths(paths):
        decision = False
        for rule in compiled:
            if match_path(rule.pattern, path):
                decision = not rule.negated
        if decision:
            selected.append(path)
    return tuple(selected)
