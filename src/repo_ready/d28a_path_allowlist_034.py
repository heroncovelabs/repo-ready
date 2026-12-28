"""Match repository-relative file paths against glob allowlists and denylists.

Paths are repository-relative POSIX paths such as ``src/pkg/a.py``.  Inputs
are normalized before matching:

* ``//`` and ``.`` segments are collapsed (``./a//b`` becomes ``a/b``);
* absolute paths, drive letters, backslashes, NUL/control characters and any
  ``..`` segment are rejected with :class:`PathAllowlistError`;
* empty results (``""`` or ``"."``) are rejected.

Patterns use the same segment syntax.  ``*``, ``?`` and ``[...]`` match within
a single segment and never cross ``/``.  A segment that is exactly ``**``
matches zero or more whole segments, so ``src/**`` matches ``src`` and every
path below it.  A pattern must match the *whole* normalized path.

A path is allowed when it matches at least one allow pattern and no deny
pattern; deny patterns always take precedence.  An empty allowlist allows
nothing.

The module is pure: it uses only the standard library and has no I/O.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from fnmatch import fnmatchcase
from functools import lru_cache
from typing import Literal

__all__ = [
    "Decision",
    "DecisionReason",
    "PathAllowlistError",
    "PathPolicy",
    "evaluate_path",
    "evaluate_paths",
    "filter_allowed_paths",
    "match_pattern",
    "normalize_pattern",
    "normalize_repo_path",
]

DecisionReason = Literal["allowed", "denied_by_rule", "not_allowlisted"]

_RECURSIVE = "**"
_FORBIDDEN_CHARS = frozenset("\\\x00")


class PathAllowlistError(ValueError):
    """Raised for malformed paths, patterns or policies."""


def _check_text(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{what} must be str, not {type(value).__name__}")
    if not value:
        raise PathAllowlistError(f"{what} must not be empty")
    for ch in value:
        if ch in _FORBIDDEN_CHARS:
            raise PathAllowlistError(
                f"{what} {value!r} contains forbidden character {ch!r}; "
                "use POSIX '/' separators"
            )
        if ord(ch) < 0x20 or ord(ch) == 0x7F:
            raise PathAllowlistError(
                f"{what} {value!r} contains control character {ord(ch):#04x}"
            )
    if value.startswith("/"):
        raise PathAllowlistError(f"{what} {value!r} must be relative, not absolute")
    if len(value) >= 2 and value[1] == ":" and value[0].isascii() and value[0].isalpha() and (
        len(value) == 2 or value[2] == "/"
    ):
        raise PathAllowlistError(f"{what} {value!r} must not contain a drive letter")
    return value


def normalize_repo_path(raw: str) -> str:
    """Return the canonical POSIX form of a repository-relative file path.

    Raises :class:`TypeError` for non-``str`` input and
    :class:`PathAllowlistError` for empty, absolute, traversing or otherwise
    malformed paths.
    """
    value = _check_text(raw, "path")
    segments: list[str] = []
    for segment in value.split("/"):
        if segment in ("", "."):
            continue
        if segment == "..":
            raise PathAllowlistError(f"path {value!r} must not contain '..' traversal")
        segments.append(segment)
    if not segments:
        raise PathAllowlistError(f"path {value!r} does not name a file")
    return "/".join(segments)


def normalize_pattern(raw: str) -> str:
    """Return the canonical form of an allowlist/denylist glob pattern.

    Each segment must be a non-empty glob segment.  ``**`` is only meaningful
    as a whole segment; ``..`` and ``.`` segments are rejected.
    """
    value = _check_text(raw, "pattern")
    segments: list[str] = []
    for segment in value.split("/"):
        if segment in ("", "."):
            continue
        if segment == "..":
            raise PathAllowlistError(f"pattern {value!r} must not contain '..' traversal")
        if _RECURSIVE in segment and segment != _RECURSIVE:
            raise PathAllowlistError(
                f"pattern {value!r}: '**' must be a whole path segment, got {segment!r}"
            )
        segments.append(segment)
    if not segments:
        raise PathAllowlistError(f"pattern {value!r} matches no path")
    return "/".join(segments)


@lru_cache(maxsize=4096)
def _match_segments(pattern: tuple[str, ...], path: tuple[str, ...]) -> bool:
    def walk(i: int, j: int) -> bool:
        if i == len(pattern):
            return j == len(path)
        if pattern[i] == _RECURSIVE:
            if walk(i + 1, j):
                return True
            return j < len(path) and walk(i, j + 1)
        if j == len(path):
            return False
        return fnmatchcase(path[j], pattern[i]) and walk(i + 1, j + 1)

    return walk(0, 0)


def match_pattern(pattern: str, path: str) -> bool:
    """Return True if the normalized ``path`` matches the glob ``pattern``."""
    pat = normalize_pattern(pattern)
    norm = normalize_repo_path(path)
    return _match_segments(tuple(pat.split("/")), tuple(norm.split("/")))


def _normalize_patterns(values: Iterable[str], what: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{what} must be an iterable of str, not a single string")
    result: list[str] = []
    for index, item in enumerate(values):
        try:
            result.append(normalize_pattern(item))
        except (TypeError, PathAllowlistError) as exc:
            raise type(exc)(f"{what}[{index}]: {exc}") from None
    return tuple(sorted(set(result)))


@dataclass(frozen=True)
class PathPolicy:
    """An immutable allowlist/denylist pair.

    Patterns are validated, normalized, de-duplicated and sorted on
    construction, so two policies built from the same patterns in any order
    compare equal.
    """

    allow: tuple[str, ...] = ()
    deny: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "allow", _normalize_patterns(self.allow, "allow"))
        object.__setattr__(self, "deny", _normalize_patterns(self.deny, "deny"))


@dataclass(frozen=True)
class Decision:
    """The outcome of evaluating one repository path against a policy."""

    path: str
    allowed: bool
    reason: DecisionReason
    rule: str | None


def evaluate_path(policy: PathPolicy, path: str) -> Decision:
    """Evaluate one path. Deny rules win over allow rules."""
    if not isinstance(policy, PathPolicy):
        raise TypeError(f"policy must be PathPolicy, not {type(policy).__name__}")
    norm = normalize_repo_path(path)
    segments = tuple(norm.split("/"))
    for rule in policy.deny:
        if _match_segments(tuple(rule.split("/")), segments):
            return Decision(norm, False, "denied_by_rule", rule)
    for rule in policy.allow:
        if _match_segments(tuple(rule.split("/")), segments):
            return Decision(norm, True, "allowed", rule)
    return Decision(norm, False, "not_allowlisted", None)


def evaluate_paths(policy: PathPolicy, paths: Iterable[str]) -> tuple[Decision, ...]:
    """Evaluate many paths; duplicates after normalization collapse to one.

    The result is sorted by normalized path, so output order is deterministic.
    """
    if isinstance(paths, (str, bytes)):
        raise TypeError("paths must be an iterable of str, not a single string")
    decisions: dict[str, Decision] = {}
    for raw in paths:
        decision = evaluate_path(policy, raw)
        decisions.setdefault(decision.path, decision)
    return tuple(decisions[key] for key in sorted(decisions))


def filter_allowed_paths(policy: PathPolicy, paths: Iterable[str]) -> tuple[str, ...]:
    """Return the sorted, de-duplicated normalized paths that the policy allows."""
    return tuple(d.path for d in evaluate_paths(policy, paths) if d.allowed)
