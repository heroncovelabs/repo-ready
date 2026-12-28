"""Parse semver version ranges and resolve matching release versions.

Pure standard library (variant d28b-031). Versions are strict release
versions ``MAJOR.MINOR.PATCH`` (no prefix, no pre-release or build metadata,
no leading zeros). A range is one or more whitespace-separated terms that
must all hold (intersection):

- ``^X.Y.Z``: compatible with ``X.Y.Z``; the left-most non-zero component
  is fixed (``^1.2.3`` is ``>=1.2.3 <2.0.0``, ``^0.2.3`` is ``>=0.2.3 <0.3.0``,
  ``^0.0.3`` is ``>=0.0.3 <0.0.4``).
- ``~X.Y.Z``: patch-level changes only (``>=X.Y.Z <X.(Y+1).0``).
- ``>=X.Y.Z``: inclusive lower bound.
- ``<X.Y.Z``: exclusive upper bound.

Malformed input raises ``ValueError``; non-string input raises ``TypeError``.
Resolution results are sorted ascending and de-duplicated, so output never
depends on input order.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Literal

__all__ = [
    "Comparator",
    "Version",
    "VersionRange",
    "matching_versions",
    "parse_range",
    "parse_version",
    "resolve_version",
]

_VERSION_RE = re.compile(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)")
_TERM_RE = re.compile(r"(\^|~|>=|<)(.*)")

Operator = Literal[">=", "<"]


@dataclass(frozen=True, order=True)
class Version:
    """A release version; ordering follows semver precedence."""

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
    """A single bound: ``>=`` (inclusive) or ``<`` (exclusive)."""

    operator: Operator
    version: Version

    def __post_init__(self) -> None:
        if self.operator not in (">=", "<"):
            raise ValueError(f"unsupported operator: {self.operator!r}")

    def matches(self, version: Version) -> bool:
        if self.operator == ">=":
            return version >= self.version
        return version < self.version

    def __str__(self) -> str:
        return f"{self.operator}{self.version}"


@dataclass(frozen=True)
class VersionRange:
    """An intersection of comparators; a version matches if all hold."""

    comparators: tuple[Comparator, ...]

    def __post_init__(self) -> None:
        if not self.comparators:
            raise ValueError("a range needs at least one comparator")

    def contains(self, version: Version) -> bool:
        return all(comparator.matches(version) for comparator in self.comparators)

    def __str__(self) -> str:
        return " ".join(str(comparator) for comparator in self.comparators)


def parse_version(text: str) -> Version:
    """Parse a strict ``MAJOR.MINOR.PATCH`` release version."""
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
    operator, raw_version = match.groups()
    try:
        version = parse_version(raw_version)
    except ValueError:
        raise ValueError(f"malformed range term: {term!r}") from None
    if operator == "^":
        return (Comparator(">=", version), Comparator("<", _caret_upper(version)))
    if operator == "~":
        upper = Version(version.major, version.minor + 1, 0)
        return (Comparator(">=", version), Comparator("<", upper))
    return (Comparator(operator, version),)


def parse_range(text: str) -> VersionRange:
    """Parse whitespace-separated ``^``, ``~``, ``>=`` and ``<`` terms."""
    if not isinstance(text, str):
        raise TypeError(f"range must be a str, got {type(text).__name__}")
    terms = text.split()
    if not terms:
        raise ValueError("range must not be empty")
    comparators: list[Comparator] = []
    for term in terms:
        comparators.extend(_parse_term(term))
    return VersionRange(tuple(comparators))


def _coerce_range(spec: VersionRange | str) -> VersionRange:
    if isinstance(spec, VersionRange):
        return spec
    return parse_range(spec)


def matching_versions(spec: VersionRange | str, versions: Iterable[str]) -> list[Version]:
    """Return the versions satisfying ``spec``, sorted ascending and de-duplicated.

    Every candidate is validated; a single malformed entry raises ``ValueError``.
    """
    version_range = _coerce_range(spec)
    if isinstance(versions, str):
        raise TypeError("versions must be an iterable of str, not a single str")
    parsed = {parse_version(candidate) for candidate in versions}
    return sorted(version for version in parsed if version_range.contains(version))


def resolve_version(spec: VersionRange | str, versions: Iterable[str]) -> Version | None:
    """Return the highest version satisfying ``spec``, or ``None`` if none do."""
    matches = matching_versions(spec, versions)
    return matches[-1] if matches else None
