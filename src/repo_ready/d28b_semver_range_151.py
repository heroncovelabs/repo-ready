"""Parse semver version ranges and resolve matching release versions.

Pure standard library. A range is one or more whitespace-separated
comparators that must all hold (logical AND). Supported comparators:

- ``^X.Y.Z``: compatible with ``X.Y.Z`` -- the left-most non-zero component
  stays fixed (``^1.2.3`` is ``>=1.2.3 <2.0.0``, ``^0.2.3`` is
  ``>=0.2.3 <0.3.0``, ``^0.0.3`` is ``>=0.0.3 <0.0.4``).
- ``~X.Y.Z``: patch-level changes (``~1.2.3`` is ``>=1.2.3 <1.3.0``).
- ``>=X.Y.Z``: at least ``X.Y.Z``.
- ``<X.Y.Z``: strictly below ``X.Y.Z``.

Versions are strict release versions ``MAJOR.MINOR.PATCH``: non-negative
integers without leading zeros, no ``v`` prefix, no pre-release or build
metadata. Malformed input raises ``ValueError``; non-string input raises
``TypeError``. Resolution results are sorted ascending and de-duplicated, so
they never depend on candidate order.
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
_COMPARATOR_RE = re.compile(r"(\^|~|>=|<)(.*)")


@dataclass(frozen=True, order=True)
class Version:
    """A release version; instances order by ``(major, minor, patch)``."""

    major: int
    minor: int
    patch: int

    def __str__(self) -> str:
        return f"{self.major}.{self.minor}.{self.patch}"


@dataclass(frozen=True)
class Comparator:
    """A primitive bound: ``op`` is ``">="`` or ``"<"``."""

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
    """An intersection of primitive comparators."""

    comparators: tuple[Comparator, ...]

    def contains(self, version: Version) -> bool:
        return all(c.matches(version) for c in self.comparators)

    def __str__(self) -> str:
        return " ".join(str(c) for c in self.comparators)


def parse_version(text: str) -> Version:
    """Parse a strict ``MAJOR.MINOR.PATCH`` release version."""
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
        return Comparator(">=", version), Comparator("<", upper)
    if op == "~":
        upper = Version(version.major, version.minor + 1, 0)
        return Comparator(">=", version), Comparator("<", upper)
    return (Comparator(op, version),)


def parse_range(text: str) -> VersionRange:
    """Parse a range such as ``"^1.2.3"`` or ``">=1.0.0 <2.0.0"``."""
    if not isinstance(text, str):
        raise TypeError(f"range must be a string, got {type(text).__name__}")
    tokens = text.split()
    if not tokens:
        raise ValueError("range must not be empty")
    comparators: list[Comparator] = []
    for token in tokens:
        match = _COMPARATOR_RE.fullmatch(token)
        if match is None:
            raise ValueError(f"invalid comparator {token!r} in range {text!r}")
        op, raw_version = match.groups()
        try:
            version = parse_version(raw_version)
        except ValueError:
            raise ValueError(f"invalid comparator {token!r} in range {text!r}") from None
        comparators.extend(_expand(op, version))
    return VersionRange(tuple(comparators))


def _coerce_range(spec: str | VersionRange) -> VersionRange:
    return spec if isinstance(spec, VersionRange) else parse_range(spec)


def resolve_versions(spec: str | VersionRange, candidates: Iterable[str]) -> list[str]:
    """Return candidates satisfying ``spec``, sorted ascending and de-duplicated.

    Every candidate is validated, so one malformed version raises even if it
    would not have matched.
    """
    version_range = _coerce_range(spec)
    versions = {parse_version(candidate) for candidate in candidates}
    return [str(v) for v in sorted(versions) if version_range.contains(v)]


def max_satisfying(spec: str | VersionRange, candidates: Iterable[str]) -> str | None:
    """Return the highest candidate satisfying ``spec``, or ``None``."""
    matches = resolve_versions(spec, candidates)
    return matches[-1] if matches else None
