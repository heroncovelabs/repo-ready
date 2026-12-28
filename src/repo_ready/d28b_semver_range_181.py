"""Parse semver version ranges and resolve matching release versions.

Pure standard library (variant d28b-181). Versions are strict release
versions ``MAJOR.MINOR.PATCH`` (non-negative integers, no leading zeros, no
prefix, no pre-release or build metadata).

A range is one or more whitespace-separated terms that must all hold:

- ``>=X.Y.Z``: at least ``X.Y.Z``.
- ``<X.Y.Z``: strictly below ``X.Y.Z``.
- ``~X.Y.Z``: patch-level changes, ``>=X.Y.Z <X.(Y+1).0``.
- ``^X.Y.Z``: changes that keep the left-most non-zero component, e.g.
  ``^1.2.3`` is ``>=1.2.3 <2.0.0``, ``^0.2.3`` is ``>=0.2.3 <0.3.0`` and
  ``^0.0.3`` is ``>=0.0.3 <0.0.4``.

``resolve_versions`` returns matching candidates sorted ascending and
de-duplicated, so results do not depend on input order.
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

_NUMBER = r"(0|[1-9][0-9]*)"
_VERSION_RE = re.compile(rf"{_NUMBER}\.{_NUMBER}\.{_NUMBER}")
_TERM_RE = re.compile(r"(\^|~|>=|<)(.*)", re.DOTALL)


@dataclass(frozen=True, order=True)
class Version:
    """A release version; instances compare numerically."""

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
    """A single bound: ``op`` is ``">="`` or ``"<"``."""

    op: str
    version: Version

    def __post_init__(self) -> None:
        if self.op not in (">=", "<"):
            raise ValueError(f"unsupported comparator operator: {self.op!r}")
        if not isinstance(self.version, Version):
            raise TypeError("version must be a Version")

    def matches(self, version: Version) -> bool:
        if self.op == ">=":
            return version >= self.version
        return version < self.version

    def __str__(self) -> str:
        return f"{self.op}{self.version}"


@dataclass(frozen=True)
class VersionRange:
    """A conjunction of comparators; every comparator must match."""

    comparators: tuple[Comparator, ...]

    def __post_init__(self) -> None:
        if not self.comparators:
            raise ValueError("a range needs at least one comparator")
        if not all(isinstance(c, Comparator) for c in self.comparators):
            raise TypeError("comparators must be Comparator instances")

    def contains(self, version: Version) -> bool:
        if not isinstance(version, Version):
            raise TypeError("version must be a Version")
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


def _expand_term(term: str) -> tuple[Comparator, ...]:
    match = _TERM_RE.fullmatch(term)
    if match is None:
        raise ValueError(f"malformed range term: {term!r}")
    op, version_text = match.groups()
    version = parse_version(version_text)
    if op in (">=", "<"):
        return (Comparator(op, version),)
    if op == "~":
        upper = Version(version.major, version.minor + 1, 0)
    elif version.major > 0:
        upper = Version(version.major + 1, 0, 0)
    elif version.minor > 0:
        upper = Version(0, version.minor + 1, 0)
    else:
        upper = Version(0, 0, version.patch + 1)
    return (Comparator(">=", version), Comparator("<", upper))


def parse_range(text: str) -> VersionRange:
    """Parse whitespace-separated ``^``, ``~``, ``>=`` and ``<`` terms."""
    if not isinstance(text, str):
        raise TypeError(f"range must be a str, got {type(text).__name__}")
    terms = text.split()
    if not terms:
        raise ValueError("range must not be empty")
    comparators: list[Comparator] = []
    for term in terms:
        comparators.extend(_expand_term(term))
    return VersionRange(tuple(comparators))


def resolve_versions(spec: str | VersionRange, candidates: Iterable[str]) -> list[Version]:
    """Return candidates matching ``spec``, sorted ascending and de-duplicated.

    Every candidate must be a well-formed version; a malformed one raises
    ``ValueError`` (or ``TypeError`` for non-strings) instead of being skipped.
    """
    version_range = spec if isinstance(spec, VersionRange) else parse_range(spec)
    if isinstance(candidates, str):
        raise TypeError("candidates must be an iterable of str, not a single str")
    versions = {parse_version(candidate) for candidate in candidates}
    return sorted(v for v in versions if version_range.contains(v))


def max_satisfying(spec: str | VersionRange, candidates: Iterable[str]) -> Version | None:
    """Return the highest candidate matching ``spec``, or ``None``."""
    matches = resolve_versions(spec, candidates)
    return matches[-1] if matches else None
