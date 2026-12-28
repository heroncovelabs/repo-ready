"""Match repository-relative file paths against glob allowlists and denylists.

A :class:`PathPolicy` holds ``allow`` and ``deny`` glob patterns.  A path is
allowed when it matches at least one ``allow`` pattern and no ``deny``
pattern; deny always wins.  An empty ``allow`` list allows nothing.

Paths and patterns are normalized to POSIX form first: backslashes become
``/`` and ``.`` and empty components are dropped.  Absolute paths, drive
letters, NUL characters and ``..`` components are rejected with
:class:`PathAllowlistError` so a path can never escape the repository.

Patterns are matched one path segment at a time: ``*``, ``?`` and ``[...]``
never cross ``/`` and matching is case-sensitive.  A segment that is exactly
``**`` matches zero or more segments, so ``docs/**`` covers ``docs/a.md`` and
``docs/x/y.md`` and ``**/*.py`` covers ``a.py`` and ``src/pkg/a.py``.

The module is pure: it never touches the filesystem.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum
from fnmatch import fnmatchcase
from pathlib import PurePosixPath, PureWindowsPath

_RECURSIVE = "**"


class PathAllowlistError(ValueError):
    """Raised for malformed paths, patterns or policy records."""


class Verdict(str, Enum):
    """Outcome of evaluating one path against a :class:`PathPolicy`."""

    ALLOWED = "allowed"
    DENIED = "denied"
    NOT_ALLOWED = "not-allowed"


@dataclass(frozen=True, order=True)
class PathDecision:
    """The verdict for one normalized path and the patterns that decided it.

    ``matched_allow`` and ``matched_deny`` are the first matching pattern of
    each list in sorted order, or ``None`` when no pattern of that list
    matched.
    """

    path: str
    verdict: Verdict
    matched_allow: str | None = None
    matched_deny: str | None = None

    @property
    def allowed(self) -> bool:
        return self.verdict is Verdict.ALLOWED


@dataclass(frozen=True)
class PathPolicy:
    """Allow and deny glob patterns for repository-relative file paths.

    Both pattern lists are normalized to sorted, de-duplicated POSIX patterns
    at construction time; invalid values raise :class:`PathAllowlistError`.
    """

    allow: tuple[str, ...] = ()
    deny: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "allow", _normalize_patterns(self.allow, "allow"))
        object.__setattr__(self, "deny", _normalize_patterns(self.deny, "deny"))

    def evaluate(self, path: str) -> PathDecision:
        """Return the :class:`PathDecision` for ``path``."""
        normalized = normalize_path(path)
        segments = tuple(normalized.split("/"))
        matched_allow = _first_match(segments, self.allow)
        matched_deny = _first_match(segments, self.deny)
        if matched_deny is not None:
            verdict = Verdict.DENIED
        elif matched_allow is not None:
            verdict = Verdict.ALLOWED
        else:
            verdict = Verdict.NOT_ALLOWED
        return PathDecision(normalized, verdict, matched_allow, matched_deny)

    def is_allowed(self, path: str) -> bool:
        """Return whether ``path`` is allowed by this policy."""
        return self.evaluate(path).allowed


def normalize_path(path: str) -> str:
    """Return ``path`` as a normalized repository-relative POSIX file path.

    Raises :class:`PathAllowlistError` for non-strings, empty paths, paths
    that name the repository root, absolute paths, drive letters, NUL
    characters and ``..`` components.
    """
    return _normalize(path, "path")


def normalize_pattern(pattern: str) -> str:
    """Return ``pattern`` normalized with the same rules as :func:`normalize_path`."""
    return _normalize(pattern, "pattern")


def match_path(path: str, pattern: str) -> bool:
    """Return whether ``path`` matches the glob ``pattern``."""
    segments = tuple(normalize_path(path).split("/"))
    return _match(segments, tuple(normalize_pattern(pattern).split("/")))


def evaluate_paths(policy: PathPolicy, paths: Iterable[str]) -> tuple[PathDecision, ...]:
    """Evaluate every path and return decisions sorted by normalized path.

    Paths that normalize to the same value yield a single decision, so the
    result is independent of input order and duplicates.
    """
    if not isinstance(policy, PathPolicy):
        raise PathAllowlistError(f"policy must be a PathPolicy, got {type(policy).__name__}")
    items = _as_tuple(paths, "paths")
    decisions: dict[str, PathDecision] = {}
    for index, path in enumerate(items):
        try:
            decision = policy.evaluate(path)
        except PathAllowlistError as exc:
            raise PathAllowlistError(f"paths[{index}]: {exc}") from None
        decisions[decision.path] = decision
    return tuple(decisions[key] for key in sorted(decisions))


def filter_allowed(policy: PathPolicy, paths: Iterable[str]) -> tuple[str, ...]:
    """Return the sorted, de-duplicated normalized paths that ``policy`` allows."""
    return tuple(d.path for d in evaluate_paths(policy, paths) if d.allowed)


def _normalize(value: str, label: str) -> str:
    if not isinstance(value, str):
        raise PathAllowlistError(f"{label} must be a string, got {type(value).__name__}")
    if "\x00" in value:
        raise PathAllowlistError(f"{label} must not contain NUL characters: {value!r}")
    text = value.strip().replace("\\", "/")
    if not text:
        raise PathAllowlistError(f"{label} must be a non-empty string")
    if PurePosixPath(text).is_absolute() or PureWindowsPath(text).drive:
        raise PathAllowlistError(f"{label} must be repository-relative: {value!r}")
    parts = [part for part in text.split("/") if part not in ("", ".")]
    if ".." in parts:
        raise PathAllowlistError(f"{label} must not escape the repository: {value!r}")
    if not parts:
        raise PathAllowlistError(f"{label} must not be the repository root: {value!r}")
    return "/".join(parts)


def _as_tuple(values: Iterable[str], label: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        raise PathAllowlistError(f"{label} must be a sequence of strings, not a single string")
    try:
        return tuple(values)
    except TypeError:
        raise PathAllowlistError(
            f"{label} must be a sequence of strings, got {type(values).__name__}"
        ) from None


def _normalize_patterns(patterns: Iterable[str], label: str) -> tuple[str, ...]:
    normalized = set()
    for index, pattern in enumerate(_as_tuple(patterns, label)):
        try:
            normalized.add(normalize_pattern(pattern))
        except PathAllowlistError as exc:
            raise PathAllowlistError(f"{label}[{index}]: {exc}") from None
    return tuple(sorted(normalized))


def _first_match(segments: tuple[str, ...], patterns: tuple[str, ...]) -> str | None:
    for pattern in patterns:
        if _match(segments, tuple(pattern.split("/"))):
            return pattern
    return None


def _match(path: tuple[str, ...], pattern: tuple[str, ...]) -> bool:
    """Return whether the path segments match the pattern segments."""
    # reachable[j] is True when pattern[:j] can match the path consumed so far.
    reachable = [False] * (len(pattern) + 1)
    reachable[0] = True
    for j, segment in enumerate(pattern):
        if segment == _RECURSIVE and reachable[j]:
            reachable[j + 1] = True
    for name in path:
        step = [False] * (len(pattern) + 1)
        for j, segment in enumerate(pattern):
            if not reachable[j]:
                continue
            if segment == _RECURSIVE:
                step[j] = True
            elif fnmatchcase(name, segment):
                step[j + 1] = True
        for j, segment in enumerate(pattern):
            if segment == _RECURSIVE and step[j]:
                step[j + 1] = True
        reachable = step
    return reachable[-1]
