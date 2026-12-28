"""POSIX-style path glob matching with ``**``, negation and traversal rejection.

Patterns and candidate paths are repository-relative POSIX paths.  A pattern
is split into ``/`` separated segments; ``*``, ``?`` and ``[...]`` match within
one segment only, and a segment that is exactly ``**`` matches zero or more
whole segments.  Candidate paths are normalized before matching: backslashes
become ``/``, ``.`` and empty components are dropped, and absolute paths or any
``..`` component raise :class:`GlobError`.

A pattern prefixed with ``!`` is a negation rule.  Rules are applied in order:
a positive pattern adds every matching path, and a negated pattern removes the
paths it matches from the result accumulated so far.  Results are returned as
sorted, de-duplicated tuples, so output never depends on input order.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import PurePosixPath, PureWindowsPath

_RECURSIVE = "**"
_NEGATION = "!"
_SEPARATOR = "/"


class GlobError(ValueError):
    """Raised for malformed patterns, paths or rules."""


@dataclass(frozen=True)
class GlobRule:
    """A single pattern, optionally negated.

    ``pattern`` is stored normalized and without the leading ``!``; ``negated``
    records whether the rule removes matches instead of adding them.
    """

    pattern: str
    negated: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.negated, bool):
            raise GlobError("negated must be a bool")
        object.__setattr__(self, "pattern", normalize_pattern(self.pattern))


def normalize_path(path: str) -> str:
    """Return ``path`` as a normalized repository-relative POSIX path.

    Raises :class:`GlobError` for non-strings, empty strings, absolute paths
    and paths containing ``..`` components.  The repository root is ``"."``.
    """
    if not isinstance(path, str):
        raise GlobError(f"path must be a string, got {type(path).__name__}")
    text = path.strip().replace("\\", "/")
    if not text:
        raise GlobError("path must be a non-empty string")
    if PurePosixPath(text).is_absolute() or PureWindowsPath(text).drive:
        raise GlobError(f"path must be repository-relative: {path!r}")
    parts = [part for part in text.split(_SEPARATOR) if part not in ("", ".")]
    if ".." in parts:
        raise GlobError(f"path must not escape the repository: {path!r}")
    return _SEPARATOR.join(parts) or "."


def normalize_pattern(pattern: str) -> str:
    """Return ``pattern`` normalized for matching.

    Backslashes become ``/``, ``.`` and empty segments are dropped.  Raises
    :class:`GlobError` for non-strings, empty patterns, absolute patterns,
    ``..`` segments and a ``!`` prefix (use :class:`GlobRule` for negation).
    """
    if not isinstance(pattern, str):
        raise GlobError(f"pattern must be a string, got {type(pattern).__name__}")
    text = pattern.strip().replace("\\", "/")
    if not text:
        raise GlobError("pattern must be a non-empty string")
    if text.startswith(_NEGATION):
        raise GlobError(f"pattern must not carry a '!' prefix: {pattern!r}")
    if PurePosixPath(text).is_absolute() or PureWindowsPath(text).drive:
        raise GlobError(f"pattern must be repository-relative: {pattern!r}")
    parts = [part for part in text.split(_SEPARATOR) if part not in ("", ".")]
    if ".." in parts:
        raise GlobError(f"pattern must not contain '..': {pattern!r}")
    if not parts:
        raise GlobError(f"pattern has no path segments: {pattern!r}")
    return _SEPARATOR.join(parts)


def parse_rule(text: str) -> GlobRule:
    """Parse ``"pattern"`` or ``"!pattern"`` into a :class:`GlobRule`."""
    if not isinstance(text, str):
        raise GlobError(f"rule must be a string, got {type(text).__name__}")
    stripped = text.strip()
    if stripped.startswith(_NEGATION):
        return GlobRule(stripped[1:], negated=True)
    return GlobRule(stripped, negated=False)


def match_segments(pattern: tuple[str, ...], path: tuple[str, ...]) -> bool:
    """Return whether the segment tuple ``path`` matches ``pattern``."""
    if not pattern:
        return not path
    head = pattern[0]
    if head == _RECURSIVE:
        # "**" consumes zero segments, or one segment and stays in effect.
        return match_segments(pattern[1:], path) or (
            bool(path) and match_segments(pattern, path[1:])
        )
    if not path:
        return False
    return fnmatchcase(path[0], head) and match_segments(pattern[1:], path[1:])


def matches(pattern: str, path: str) -> bool:
    """Return whether ``path`` matches ``pattern`` exactly (no subtree grant)."""
    pattern_parts = tuple(normalize_pattern(pattern).split(_SEPARATOR))
    path_norm = normalize_path(path)
    path_parts = () if path_norm == "." else tuple(path_norm.split(_SEPARATOR))
    return match_segments(pattern_parts, path_parts)


def filter_paths(paths: Iterable[str], rules: Iterable[GlobRule | str]) -> tuple[str, ...]:
    """Return the sorted, de-duplicated paths selected by ``rules``.

    ``rules`` are applied in order: a positive rule adds the paths it matches,
    a negated rule (``"!pattern"`` or ``GlobRule(..., negated=True)``) removes
    them.  At least one positive rule is required, otherwise nothing is
    selected and :class:`GlobError` is raised.  Every path must be valid.
    """
    if isinstance(paths, str):
        raise GlobError("paths must be an iterable of strings, not a string")
    normalized = [normalize_path(path) for path in paths]
    parsed: list[GlobRule] = []
    for rule in rules:
        if isinstance(rule, GlobRule):
            parsed.append(rule)
        elif isinstance(rule, str):
            parsed.append(parse_rule(rule))
        else:
            raise GlobError(f"rule must be a GlobRule or string, got {type(rule).__name__}")
    if not parsed:
        raise GlobError("at least one rule is required")
    if not any(not rule.negated for rule in parsed):
        raise GlobError("at least one positive (non-negated) rule is required")

    selected: set[str] = set()
    for rule in parsed:
        pattern_parts = tuple(rule.pattern.split(_SEPARATOR))
        hits = {
            path
            for path in normalized
            if match_segments(pattern_parts, () if path == "." else tuple(path.split(_SEPARATOR)))
        }
        if rule.negated:
            selected -= hits
        else:
            selected |= hits
    return tuple(sorted(selected))
