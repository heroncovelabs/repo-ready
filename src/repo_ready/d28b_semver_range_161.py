"""Parse semver version ranges and resolve matching release versions.

Pure standard library. A range is one or more whitespace-separated terms that
must all hold (logical AND). Supported terms, each followed by a strict
``MAJOR.MINOR.PATCH`` release version (no prefix, no leading zeros, no
pre-release or build metadata):

- ``^X.Y.Z``: compatible changes. Expands to ``>=X.Y.Z <next`` where ``next``
  bumps the left-most non-zero component (``^1.2.3`` -> ``<2.0.0``,
  ``^0.2.3`` -> ``<0.3.0``, ``^0.0.3`` -> ``<0.0.4``).
- ``~X.Y.Z``: patch-level changes. Expands to ``>=X.Y.Z <X.(Y+1).0``.
- ``>=X.Y.Z``: inclusive lower bound.
- ``<X.Y.Z``: exclusive upper bound.

``resolve_versions`` returns matching versions sorted ascending and
de-duplicated, so results never depend on input order.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "Comparator",
    "SemverRangeError",
    "Version",
    "VersionRange",
    "max_satisfying",
    "parse_range",
    "parse_version",
    "resolve_versions",
]

_VERSION_RE = re.compile(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)")
_TERM_RE = re.compile(r"(\^|~|>=|<)(.*)")
_OPERATORS = (">=", "<")


class SemverRangeError(ValueError):
    """Raised when a version or range string is malformed."""


@dataclass(frozen=True, order=True)
class Version:
    """A release version; ordering is numeric by (major, minor, patch)."""

    major: int
    minor: int
    patch: int

    def __post_init__(self) -> None:
        for name in ("major", "minor", "patch"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an int, got {type(value).__name__}")
            if value < 0:
                raise SemverRangeError(f"{name} must be non-negative, got {value}")

    def __str__(self) -> str:
        return f"{self.major}.{self.minor}.{self.patch}"


@dataclass(frozen=True)
class Comparator:
    """A single bound: ``>=`` (inclusive lower) or ``<`` (exclusive upper)."""

    operator: str
    version: Version

    def __post_init__(self) -> None:
        if self.operator not in _OPERATORS:
            raise SemverRangeError(f"unsupported operator: {self.operator!r}")
        if not isinstance(self.version, Version):
            raise TypeError("version must be a Version")

    def matches(self, version: Version) -> bool:
        if self.operator == ">=":
            return version >= self.version
        return version < self.version

    def __str__(self) -> str:
        return f"{self.operator}{self.version}"


@dataclass(frozen=True)
class VersionRange:
    """A conjunction of comparators; a version matches when all of them do."""

    comparators: tuple[Comparator, ...]

    def __post_init__(self) -> None:
        if not self.comparators:
            raise SemverRangeError("range must contain at least one comparator")

    def contains(self, version: Version) -> bool:
        return all(c.matches(version) for c in self.comparators)

    def __str__(self) -> str:
        return " ".join(str(c) for c in self.comparators)


def parse_version(text: str) -> Version:
    """Parse a strict ``MAJOR.MINOR.PATCH`` release version."""
    if not isinstance(text, str):
        raise TypeError(f"version must be a str, got {type(text).__name__}")
    match = _VERSION_RE.fullmatch(text)
    if match is None:
        raise SemverRangeError(f"malformed version: {text!r}")
    major, minor, patch = (int(part) for part in match.groups())
    return Version(major, minor, patch)


def _caret_upper(version: Version) -> Version:
    if version.major > 0:
        return Version(version.major + 1, 0, 0)
    if version.minor > 0:
        return Version(0, version.minor + 1, 0)
    return Version(0, 0, version.patch + 1)


def _parse_term(term: str) -> tuple[Comparator, ...]:
    match = _TERM_RE.fullmatch(term)
    if match is None:
        raise SemverRangeError(f"malformed range term: {term!r}")
    operator, rest = match.groups()
    version = parse_version(rest)
    if operator == "^":
        return Comparator(">=", version), Comparator("<", _caret_upper(version))
    if operator == "~":
        upper = Version(version.major, version.minor + 1, 0)
        return Comparator(">=", version), Comparator("<", upper)
    return (Comparator(operator, version),)


def parse_range(text: str) -> VersionRange:
    """Parse whitespace-separated range terms into a ``VersionRange``."""
    if not isinstance(text, str):
        raise TypeError(f"range must be a str, got {type(text).__name__}")
    terms = text.split()
    if not terms:
        raise SemverRangeError("range must not be empty")
    comparators: list[Comparator] = []
    for term in terms:
        comparators.extend(_parse_term(term))
    return VersionRange(tuple(comparators))


def _coerce_range(spec: VersionRange | str) -> VersionRange:
    return spec if isinstance(spec, VersionRange) else parse_range(spec)


def _coerce_version(value: Version | str) -> Version:
    return value if isinstance(value, Version) else parse_version(value)


def resolve_versions(
    spec: VersionRange | str, versions: Iterable[Version | str]
) -> list[Version]:
    """Return the versions matching ``spec``, sorted ascending and de-duplicated.

    Every candidate is validated, so a malformed entry raises even when it
    would not have matched.
    """
    version_range = _coerce_range(spec)
    candidates = {_coerce_version(v) for v in versions}
    return sorted(v for v in candidates if version_range.contains(v))


def max_satisfying(
    spec: VersionRange | str, versions: Iterable[Version | str]
) -> Version | None:
    """Return the highest version matching ``spec``, or ``None`` if none do."""
    matches = resolve_versions(spec, versions)
    return matches[-1] if matches else None
