"""Parse semver ranges and resolve matching release versions (variant d28b-061).

Pure standard library. Versions are strict ``MAJOR.MINOR.PATCH`` release
versions: non-negative integers without leading zeros, no prefix, no
pre-release or build metadata, no surrounding whitespace.

A range is one or more whitespace-separated comparators that must all hold:

- ``^X.Y.Z``: compatible with ``X.Y.Z``; the left-most non-zero component is
  fixed (``^1.2.3`` -> ``>=1.2.3 <2.0.0``, ``^0.2.3`` -> ``>=0.2.3 <0.3.0``,
  ``^0.0.3`` -> ``>=0.0.3 <0.0.4``).
- ``~X.Y.Z``: patch-level changes (``~1.2.3`` -> ``>=1.2.3 <1.3.0``).
- ``>=X.Y.Z``: inclusive lower bound.
- ``<X.Y.Z``: exclusive upper bound.

Malformed input raises ``ValueError``; non-string input raises ``TypeError``.
Resolved versions are de-duplicated and returned in ascending order, so the
result never depends on the order of the candidates.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "Comparator",
    "Version",
    "VersionRange",
    "max_satisfying",
    "parse_range",
    "parse_version",
    "resolve_versions",
]

_VERSION_RE = re.compile(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)")
_COMPARATOR_RE = re.compile(r"(\^|~|>=|<)(.*)", re.DOTALL)
_OPERATORS = ("^", "~", ">=", "<")


@dataclass(frozen=True, order=True)
class Version:
    """A release version; instances order by ``(major, minor, patch)``."""

    major: int
    minor: int
    patch: int

    def __post_init__(self) -> None:
        for name in ("major", "minor", "patch"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{name} must be an int, got {type(value).__name__}")
            if value < 0:
                raise ValueError(f"{name} must be non-negative, got {value}")

    def __str__(self) -> str:
        return f"{self.major}.{self.minor}.{self.patch}"


@dataclass(frozen=True)
class Comparator:
    """A single range comparator such as ``^1.2.3`` or ``<2.0.0``."""

    operator: str
    version: Version

    def __post_init__(self) -> None:
        if self.operator not in _OPERATORS:
            raise ValueError(f"unsupported operator: {self.operator!r}")
        if not isinstance(self.version, Version):
            raise TypeError("version must be a Version")

    @property
    def lower(self) -> Version | None:
        """Inclusive lower bound, or ``None`` when unbounded below."""
        return None if self.operator == "<" else self.version

    @property
    def upper(self) -> Version | None:
        """Exclusive upper bound, or ``None`` when unbounded above."""
        v = self.version
        if self.operator == "<":
            return v
        if self.operator == "~":
            return Version(v.major, v.minor + 1, 0)
        if self.operator == "^":
            if v.major > 0:
                return Version(v.major + 1, 0, 0)
            if v.minor > 0:
                return Version(0, v.minor + 1, 0)
            return Version(0, 0, v.patch + 1)
        return None

    def matches(self, version: Version) -> bool:
        lower, upper = self.lower, self.upper
        return (lower is None or version >= lower) and (
            upper is None or version < upper
        )

    def __str__(self) -> str:
        return f"{self.operator}{self.version}"


@dataclass(frozen=True)
class VersionRange:
    """An intersection of one or more comparators."""

    comparators: tuple[Comparator, ...]

    def __post_init__(self) -> None:
        if not self.comparators:
            raise ValueError("a range needs at least one comparator")

    def matches(self, version: Version) -> bool:
        return all(c.matches(version) for c in self.comparators)

    def __str__(self) -> str:
        return " ".join(str(c) for c in self.comparators)


def parse_version(text: str) -> Version:
    """Parse a strict ``MAJOR.MINOR.PATCH`` string."""
    if not isinstance(text, str):
        raise TypeError(f"version must be a str, got {type(text).__name__}")
    match = _VERSION_RE.fullmatch(text)
    if match is None:
        raise ValueError(f"malformed version: {text!r}")
    major, minor, patch = (int(part) for part in match.groups())
    return Version(major, minor, patch)


def _parse_comparator(token: str) -> Comparator:
    match = _COMPARATOR_RE.fullmatch(token)
    if match is None:
        raise ValueError(f"malformed comparator: {token!r}")
    operator, version_text = match.groups()
    try:
        version = parse_version(version_text)
    except ValueError:
        raise ValueError(f"malformed comparator: {token!r}") from None
    return Comparator(operator, version)


def parse_range(text: str) -> VersionRange:
    """Parse whitespace-separated comparators, e.g. ``">=1.2.0 <2.0.0"``."""
    if not isinstance(text, str):
        raise TypeError(f"range must be a str, got {type(text).__name__}")
    tokens = text.split()
    if not tokens:
        raise ValueError("range must not be empty")
    return VersionRange(tuple(_parse_comparator(token) for token in tokens))


def _as_range(spec: str | VersionRange) -> VersionRange:
    return spec if isinstance(spec, VersionRange) else parse_range(spec)


def resolve_versions(
    spec: str | VersionRange, candidates: Iterable[str]
) -> list[Version]:
    """Return candidates satisfying ``spec``, de-duplicated and ascending.

    Every candidate is validated; one malformed candidate raises ``ValueError``.
    """
    version_range = _as_range(spec)
    if isinstance(candidates, str):
        raise TypeError("candidates must be an iterable of str, not a str")
    versions = {parse_version(candidate) for candidate in candidates}
    return sorted(v for v in versions if version_range.matches(v))


def max_satisfying(
    spec: str | VersionRange, candidates: Iterable[str]
) -> Version | None:
    """Return the highest candidate satisfying ``spec``, or ``None``."""
    matches = resolve_versions(spec, candidates)
    return matches[-1] if matches else None
