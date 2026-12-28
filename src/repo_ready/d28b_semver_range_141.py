"""Parse semver version ranges and resolve matching release versions.

Pure standard library. Supported range syntax (whitespace separates
comparators, which are combined with AND):

- ``^X.Y.Z``: compatible with X.Y.Z. For X > 0: ``>=X.Y.Z <(X+1).0.0``;
  for X == 0 and Y > 0: ``>=X.Y.Z <0.(Y+1).0``; for X == Y == 0:
  ``>=0.0.Z <0.0.(Z+1)``.
- ``~X.Y.Z``: ``>=X.Y.Z <X.(Y+1).0``.
- ``>=V``, ``<V``: plain bounds on a release version ``V``.

Versions are strict ``MAJOR.MINOR.PATCH`` with non-negative integer parts
and no leading zeros. Only release versions are matched; candidates are
de-duplicated and returned in ascending order.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from collections.abc import Iterable
from typing import Literal, Union

__all__ = [
    "Version",
    "Comparator",
    "VersionRange",
    "parse_version",
    "parse_range",
    "satisfies",
    "resolve_versions",
    "max_satisfying",
]

_VERSION_RE = re.compile(r"^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$")
_OPERATORS = ("^", "~", ">=", "<")

Operator = Literal["^", "~", ">=", "<"]


@dataclass(frozen=True, order=True)
class Version:
    """A release version ``MAJOR.MINOR.PATCH``; ordering is semver order."""

    major: int
    minor: int
    patch: int

    def __post_init__(self) -> None:
        for name in ("major", "minor", "patch"):
            value = getattr(self, name)
            if type(value) is not int:
                raise TypeError(f"{name} must be int, got {type(value).__name__}")
            if value < 0:
                raise ValueError(f"{name} must be non-negative, got {value}")

    def __str__(self) -> str:
        return f"{self.major}.{self.minor}.{self.patch}"


@dataclass(frozen=True)
class Comparator:
    """A single operator applied to a version, e.g. ``>=1.2.0``."""

    operator: Operator
    version: Version

    def __post_init__(self) -> None:
        if type(self.operator) is not str or self.operator not in _OPERATORS:
            raise ValueError(f"unsupported operator: {self.operator!r}")
        if type(self.version) is not Version:
            raise TypeError("version must be a Version")

    def matches(self, version: Version) -> bool:
        """Return True if ``version`` satisfies this comparator alone."""
        if type(version) is not Version:
            raise TypeError("version must be a Version")
        if self.operator == ">=":
            return version >= self.version
        if self.operator == "<":
            return version < self.version
        if self.operator == "~":
            upper = Version(self.version.major, self.version.minor + 1, 0)
            return self.version <= version < upper
        # "^"
        return self.version <= version < _caret_upper(self.version)


def _caret_upper(v: Version) -> Version:
    if v.major > 0:
        return Version(v.major + 1, 0, 0)
    if v.minor > 0:
        return Version(0, v.minor + 1, 0)
    return Version(0, 0, v.patch + 1)


@dataclass(frozen=True)
class VersionRange:
    """A conjunction of comparators; a version matches if all comparators do."""

    comparators: tuple[Comparator, ...]

    def __post_init__(self) -> None:
        if type(self.comparators) is not tuple:
            raise TypeError("comparators must be a tuple")
        if not self.comparators:
            raise ValueError("a range needs at least one comparator")
        for c in self.comparators:
            if type(c) is not Comparator:
                raise TypeError("comparators must contain only Comparator")

    def matches(self, version: Version) -> bool:
        """Return True if ``version`` satisfies every comparator."""
        return all(c.matches(version) for c in self.comparators)


RangeLike = Union[str, VersionRange]
VersionLike = Union[str, Version]


def parse_version(text: object) -> Version:
    """Parse a strict ``MAJOR.MINOR.PATCH`` string.

    Raises TypeError for non-strings and ValueError for malformed text
    (including surrounding whitespace, leading zeros, or extra parts).
    """
    if type(text) is not str:
        raise TypeError(f"version must be str, got {type(text).__name__}")
    match = _VERSION_RE.match(text)
    if match is None:
        raise ValueError(f"malformed version: {text!r}")
    major, minor, patch = (int(g) for g in match.groups())
    return Version(major, minor, patch)


def _parse_comparator(token: str) -> Comparator:
    for op in _OPERATORS:
        if token.startswith(op):
            return Comparator(op, parse_version(token[len(op):]))  # type: ignore[arg-type]
    raise ValueError(f"comparator needs an operator (^, ~, >=, <): {token!r}")


def parse_range(text: object) -> VersionRange:
    """Parse a range string such as ``"^1.2.0"`` or ``">=1.0.0 <2.0.0"``.

    Raises TypeError for non-strings and ValueError for empty or malformed
    ranges.
    """
    if type(text) is not str:
        raise TypeError(f"range must be str, got {type(text).__name__}")
    tokens = text.split()
    if not tokens:
        raise ValueError("range must not be empty")
    comparators = []
    for token in tokens:
        # Operators are followed directly by the version, so "^ 1.2.0" is
        # rejected: the lone operator token has no version to parse.
        comparators.append(_parse_comparator(token))
    return VersionRange(tuple(comparators))


def _coerce_range(rng: RangeLike) -> VersionRange:
    if type(rng) is VersionRange:
        return rng
    if type(rng) is str:
        return parse_range(rng)
    raise TypeError(f"range must be str or VersionRange, got {type(rng).__name__}")


def _coerce_version(v: VersionLike) -> Version:
    if type(v) is Version:
        return v
    if type(v) is str:
        return parse_version(v)
    raise TypeError(f"version must be str or Version, got {type(v).__name__}")


def satisfies(version: VersionLike, rng: RangeLike) -> bool:
    """Return True if ``version`` is inside ``rng``."""
    return _coerce_range(rng).matches(_coerce_version(version))


def resolve_versions(candidates: Iterable[VersionLike], rng: RangeLike) -> tuple[Version, ...]:
    """Return the distinct candidates satisfying ``rng``, sorted ascending.

    ``candidates`` must be an iterable of strings or Version objects; a bare
    string is rejected rather than iterated character by character. Any
    malformed candidate raises ValueError, so bad input is never silently
    dropped.
    """
    if type(candidates) is str or type(candidates) is bytes:
        raise TypeError("candidates must be an iterable of versions, not a string")
    if not isinstance(candidates, Iterable):
        raise TypeError("candidates must be an iterable")
    parsed = {_coerce_version(c) for c in candidates}
    parsed_range = _coerce_range(rng)
    return tuple(sorted(v for v in parsed if parsed_range.matches(v)))


def max_satisfying(candidates: Iterable[VersionLike], rng: RangeLike) -> Version | None:
    """Return the highest candidate satisfying ``rng``, or None if none match."""
    matches = resolve_versions(candidates, rng)
    return matches[-1] if matches else None
