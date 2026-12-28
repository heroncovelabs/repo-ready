"""Parse semver version ranges and resolve matching release versions.

Pure standard library. Versions are strict ``MAJOR.MINOR.PATCH`` releases
(no ``v`` prefix, no leading zeros, no pre-release or build metadata).

A range is one or more whitespace-separated terms that must all hold:

- ``^X.Y.Z``: compatible with ``X.Y.Z`` -- the left-most non-zero component
  may not change (``^1.2.3`` is ``>=1.2.3 <2.0.0``, ``^0.2.3`` is
  ``>=0.2.3 <0.3.0``, ``^0.0.3`` is ``>=0.0.3 <0.0.4``).
- ``~X.Y.Z``: patch-level changes only (``>=X.Y.Z <X.(Y+1).0``).
- ``>=X.Y.Z``: at or above ``X.Y.Z``.
- ``<X.Y.Z``: strictly below ``X.Y.Z``.

``resolve_versions`` returns matches sorted ascending and de-duplicated, so
results never depend on the order of the input.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Literal

__all__ = [
    "Comparator",
    "Version",
    "VersionRange",
    "max_satisfying",
    "parse_range",
    "parse_version",
    "resolve_versions",
]

Operator = Literal[">=", "<"]

_VERSION_RE = re.compile(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)")
_TERM_RE = re.compile(r"(\^|~|>=|<)(.*)", re.DOTALL)


@dataclass(frozen=True, order=True)
class Version:
    """A release version; instances order by ``(major, minor, patch)``."""

    major: int
    minor: int
    patch: int

    def __post_init__(self) -> None:
        for name in ("major", "minor", "patch"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an int, got {type(value).__name__}")
            if value < 0:
                raise ValueError(f"{name} must be non-negative, got {value}")

    def __str__(self) -> str:
        return f"{self.major}.{self.minor}.{self.patch}"


@dataclass(frozen=True)
class Comparator:
    """A single bound such as ``>=1.2.3`` or ``<2.0.0``."""

    operator: Operator
    version: Version

    def __post_init__(self) -> None:
        if self.operator not in (">=", "<"):
            raise ValueError(f"unsupported operator: {self.operator!r}")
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
    """An intersection of comparators; a version matches when all hold."""

    comparators: tuple[Comparator, ...]

    def __post_init__(self) -> None:
        if not self.comparators:
            raise ValueError("a range needs at least one comparator")
        if not all(isinstance(item, Comparator) for item in self.comparators):
            raise TypeError("comparators must be Comparator instances")

    def contains(self, version: Version) -> bool:
        if not isinstance(version, Version):
            raise TypeError("version must be a Version")
        return all(comparator.matches(version) for comparator in self.comparators)

    def __str__(self) -> str:
        return " ".join(str(comparator) for comparator in self.comparators)


def parse_version(text: str) -> Version:
    """Parse a strict ``MAJOR.MINOR.PATCH`` string into a :class:`Version`."""
    if not isinstance(text, str):
        raise TypeError(f"version must be a str, got {type(text).__name__}")
    match = _VERSION_RE.fullmatch(text)
    if match is None:
        raise ValueError(f"malformed version: {text!r}")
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
        raise ValueError(f"malformed range term: {term!r}")
    operator, version_text = match.groups()
    try:
        version = parse_version(version_text)
    except ValueError:
        raise ValueError(f"malformed range term: {term!r}") from None
    if operator == "^":
        return Comparator(">=", version), Comparator("<", _caret_upper(version))
    if operator == "~":
        upper = Version(version.major, version.minor + 1, 0)
        return Comparator(">=", version), Comparator("<", upper)
    return (Comparator(operator, version),)


def parse_range(text: str) -> VersionRange:
    """Parse a whitespace-separated list of ``^``, ``~``, ``>=``, ``<`` terms."""
    if not isinstance(text, str):
        raise TypeError(f"range must be a str, got {type(text).__name__}")
    terms = text.split()
    if not terms:
        raise ValueError("range must not be empty")
    comparators: list[Comparator] = []
    for term in terms:
        comparators.extend(_parse_term(term))
    return VersionRange(tuple(comparators))


def _coerce_range(spec: str | VersionRange) -> VersionRange:
    if isinstance(spec, VersionRange):
        return spec
    return parse_range(spec)


def _coerce_version(item: str | Version) -> Version:
    if isinstance(item, Version):
        return item
    return parse_version(item)


def resolve_versions(
    spec: str | VersionRange, versions: Iterable[str | Version]
) -> list[Version]:
    """Return the versions matching ``spec``, sorted ascending and unique.

    Every candidate is validated, so one malformed entry raises even when
    it would not have matched.
    """
    version_range = _coerce_range(spec)
    candidates = {_coerce_version(item) for item in versions}
    return sorted(item for item in candidates if version_range.contains(item))


def max_satisfying(
    spec: str | VersionRange, versions: Iterable[str | Version]
) -> Version | None:
    """Return the highest version matching ``spec``, or ``None`` if none do."""
    matches = resolve_versions(spec, versions)
    return matches[-1] if matches else None
