"""Parse semver ranges and resolve the release versions that satisfy them.

Pure standard library. Versions are strict ``MAJOR.MINOR.PATCH`` release
numbers (no prefix, pre-release or build metadata, no leading zeros). A range
is one or more whitespace-separated comparators that must all hold:

- ``^X.Y.Z``: compatible with ``X.Y.Z`` -- the left-most non-zero component
  may not change (``^1.2.3`` is ``>=1.2.3 <2.0.0``, ``^0.2.3`` is
  ``>=0.2.3 <0.3.0``, ``^0.0.3`` is ``>=0.0.3 <0.0.4``).
- ``~X.Y.Z``: patch-level changes only (``>=X.Y.Z <X.(Y+1).0``).
- ``>=X.Y.Z``: at least ``X.Y.Z``.
- ``<X.Y.Z``: strictly below ``X.Y.Z``.

Caret and tilde comparators are expanded into ``>=``/``<`` bounds when parsed.
Resolution results are de-duplicated and sorted ascending, so they never
depend on input order.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "Comparator",
    "Version",
    "VersionRange",
    "matching_versions",
    "max_satisfying",
    "parse_range",
    "parse_version",
]

_NUMBER = r"(0|[1-9][0-9]*)"
_VERSION_RE = re.compile(rf"{_NUMBER}\.{_NUMBER}\.{_NUMBER}")
_COMPARATOR_RE = re.compile(r"(\^|~|>=|<)(.*)")


@dataclass(frozen=True, order=True)
class Version:
    """A release version; ordering follows semver precedence."""

    major: int
    minor: int
    patch: int

    def __str__(self) -> str:
        return f"{self.major}.{self.minor}.{self.patch}"


@dataclass(frozen=True)
class Comparator:
    """A single bound: ``op`` is ``">="`` or ``"<"``."""

    op: str
    version: Version

    def matches(self, version: Version) -> bool:
        if self.op == ">=":
            return version >= self.version
        return version < self.version

    def __str__(self) -> str:
        return f"{self.op}{self.version}"


@dataclass(frozen=True)
class VersionRange:
    """A conjunction of comparators; a version matches when all of them hold."""

    comparators: tuple[Comparator, ...]

    def matches(self, version: Version) -> bool:
        return all(comparator.matches(version) for comparator in self.comparators)

    def __str__(self) -> str:
        return " ".join(str(comparator) for comparator in self.comparators)


def parse_version(text: str) -> Version:
    """Parse a strict ``MAJOR.MINOR.PATCH`` string."""
    if not isinstance(text, str):
        raise TypeError(f"version must be a string, got {type(text).__name__}")
    match = _VERSION_RE.fullmatch(text)
    if match is None:
        raise ValueError(f"invalid version: {text!r}")
    major, minor, patch = (int(part) for part in match.groups())
    return Version(major, minor, patch)


def _expand(op: str, version: Version) -> tuple[Comparator, ...]:
    if op == "^":
        if version.major > 0:
            upper = Version(version.major + 1, 0, 0)
        elif version.minor > 0:
            upper = Version(0, version.minor + 1, 0)
        else:
            upper = Version(0, 0, version.patch + 1)
    elif op == "~":
        upper = Version(version.major, version.minor + 1, 0)
    else:
        return (Comparator(op, version),)
    return (Comparator(">=", version), Comparator("<", upper))


def parse_range(text: str) -> VersionRange:
    """Parse whitespace-separated ``^``, ``~``, ``>=`` and ``<`` comparators."""
    if not isinstance(text, str):
        raise TypeError(f"range must be a string, got {type(text).__name__}")
    tokens = text.split()
    if not tokens:
        raise ValueError("range must not be empty")
    comparators: list[Comparator] = []
    for token in tokens:
        match = _COMPARATOR_RE.fullmatch(token)
        if match is None:
            raise ValueError(f"invalid comparator: {token!r}")
        op, raw_version = match.groups()
        try:
            version = parse_version(raw_version)
        except ValueError:
            raise ValueError(f"invalid comparator: {token!r}") from None
        comparators.extend(_expand(op, version))
    return VersionRange(tuple(comparators))


def _coerce_range(version_range: VersionRange | str) -> VersionRange:
    if isinstance(version_range, VersionRange):
        return version_range
    return parse_range(version_range)


def matching_versions(version_range: VersionRange | str, versions: Iterable[str]) -> list[Version]:
    """Return the distinct versions satisfying the range, sorted ascending.

    Every candidate is validated, so a malformed version raises even when it
    would not have matched.
    """
    parsed_range = _coerce_range(version_range)
    if isinstance(versions, str):
        raise TypeError("versions must be an iterable of strings, not a string")
    candidates = {parse_version(raw) for raw in versions}
    return sorted(version for version in candidates if parsed_range.matches(version))


def max_satisfying(version_range: VersionRange | str, versions: Iterable[str]) -> Version | None:
    """Return the highest version satisfying the range, or ``None``."""
    matches = matching_versions(version_range, versions)
    return matches[-1] if matches else None
