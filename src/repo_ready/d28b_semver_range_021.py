"""Parse semver version ranges and resolve matching releases (variant d28b-021).

Pure standard library. Versions are strict ``MAJOR.MINOR.PATCH`` release
numbers (no ``v`` prefix, pre-release or build metadata, no leading zeros).

A range is one or more whitespace-separated comparators, all of which must
hold (logical AND). Supported comparators:

- ``^X.Y.Z``: compatible with ``X.Y.Z``; the left-most non-zero component is
  fixed (``^1.2.3`` -> ``>=1.2.3 <2.0.0``, ``^0.2.3`` -> ``>=0.2.3 <0.3.0``,
  ``^0.0.3`` -> ``>=0.0.3 <0.0.4``).
- ``~X.Y.Z``: patch-level changes (``~1.2.3`` -> ``>=1.2.3 <1.3.0``).
- ``>=X.Y.Z``: inclusive lower bound.
- ``<X.Y.Z``: exclusive upper bound.

Invalid input raises ``SemverRangeError`` (a ``ValueError``) or ``TypeError``
for non-string values. Resolution results are de-duplicated and sorted
ascending, independent of input order.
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

_NUMBER = r"(0|[1-9][0-9]*)"
_VERSION_RE = re.compile(rf"{_NUMBER}\.{_NUMBER}\.{_NUMBER}")
_COMPARATOR_RE = re.compile(r"(\^|~|>=|<)(.*)")
_OPERATORS = ("^", "~", ">=", "<")


class SemverRangeError(ValueError):
    """Raised when a version or range string is malformed."""


@dataclass(frozen=True, order=True)
class Version:
    """A release version ``major.minor.patch``; ordered numerically."""

    major: int
    minor: int
    patch: int

    def __post_init__(self) -> None:
        for name in ("major", "minor", "patch"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{name} must be an int, got {type(value).__name__}")
            if value < 0:
                raise SemverRangeError(f"{name} must be non-negative, got {value}")

    def __str__(self) -> str:
        return f"{self.major}.{self.minor}.{self.patch}"


@dataclass(frozen=True)
class Comparator:
    """A single range constraint such as ``^1.2.3`` or ``<2.0.0``."""

    operator: str
    version: Version

    def __post_init__(self) -> None:
        if self.operator not in _OPERATORS:
            raise SemverRangeError(f"unsupported operator: {self.operator!r}")
        if not isinstance(self.version, Version):
            raise TypeError("version must be a Version")

    def bounds(self) -> tuple[Version | None, Version | None]:
        """Return ``(inclusive_lower, exclusive_upper)``; ``None`` is unbounded."""
        v = self.version
        if self.operator == ">=":
            return v, None
        if self.operator == "<":
            return None, v
        if self.operator == "~":
            return v, Version(v.major, v.minor + 1, 0)
        if v.major > 0:
            return v, Version(v.major + 1, 0, 0)
        if v.minor > 0:
            return v, Version(0, v.minor + 1, 0)
        return v, Version(0, 0, v.patch + 1)

    def matches(self, version: Version) -> bool:
        lower, upper = self.bounds()
        if lower is not None and version < lower:
            return False
        return upper is None or version < upper

    def __str__(self) -> str:
        return f"{self.operator}{self.version}"


@dataclass(frozen=True)
class VersionRange:
    """An intersection of one or more comparators."""

    comparators: tuple[Comparator, ...]

    def __post_init__(self) -> None:
        if not self.comparators:
            raise SemverRangeError("range must contain at least one comparator")
        for comparator in self.comparators:
            if not isinstance(comparator, Comparator):
                raise TypeError("comparators must be Comparator instances")

    def matches(self, version: Version) -> bool:
        return all(comparator.matches(version) for comparator in self.comparators)

    def __str__(self) -> str:
        return " ".join(str(comparator) for comparator in self.comparators)


def parse_version(text: str) -> Version:
    """Parse a strict ``MAJOR.MINOR.PATCH`` string."""
    if not isinstance(text, str):
        raise TypeError(f"version must be a str, got {type(text).__name__}")
    match = _VERSION_RE.fullmatch(text)
    if match is None:
        raise SemverRangeError(f"malformed version: {text!r}")
    major, minor, patch = (int(part) for part in match.groups())
    return Version(major, minor, patch)


def _parse_comparator(token: str) -> Comparator:
    match = _COMPARATOR_RE.fullmatch(token)
    if match is None:
        raise SemverRangeError(f"missing or unsupported operator in {token!r}")
    operator, version_text = match.groups()
    return Comparator(operator, parse_version(version_text))


def parse_range(text: str) -> VersionRange:
    """Parse whitespace-separated comparators into a ``VersionRange``."""
    if not isinstance(text, str):
        raise TypeError(f"range must be a str, got {type(text).__name__}")
    tokens = text.split()
    if not tokens:
        raise SemverRangeError("range must not be empty")
    return VersionRange(tuple(_parse_comparator(token) for token in tokens))


def _coerce_range(spec: str | VersionRange) -> VersionRange:
    return spec if isinstance(spec, VersionRange) else parse_range(spec)


def resolve_versions(
    spec: str | VersionRange, candidates: Iterable[str | Version]
) -> list[Version]:
    """Return de-duplicated candidates matching ``spec``, sorted ascending.

    Every candidate is validated; a single malformed entry raises.
    """
    version_range = _coerce_range(spec)
    parsed = {
        candidate if isinstance(candidate, Version) else parse_version(candidate)
        for candidate in candidates
    }
    return sorted(version for version in parsed if version_range.matches(version))


def max_satisfying(
    spec: str | VersionRange, candidates: Iterable[str | Version]
) -> Version | None:
    """Return the highest candidate matching ``spec``, or ``None``."""
    matching = resolve_versions(spec, candidates)
    return matching[-1] if matching else None
