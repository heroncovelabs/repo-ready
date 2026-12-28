"""Parse semver version ranges and resolve matching release versions (variant d28b-041).

Pure standard library. Versions are strict release versions ``MAJOR.MINOR.PATCH``
(non-negative integers, no leading zeros, no prefix, no pre-release or build
metadata). A range is one or more whitespace-separated comparators, all of
which must hold (logical AND):

- ``^X.Y.Z``: compatible with ``X.Y.Z`` -- ``>=X.Y.Z`` and below the next bump
  of the left-most non-zero component (``^1.2.3`` -> ``<2.0.0``,
  ``^0.2.3`` -> ``<0.3.0``, ``^0.0.3`` -> ``<0.0.4``).
- ``~X.Y.Z``: patch-level changes -- ``>=X.Y.Z`` and ``<X.(Y+1).0``.
- ``>=X.Y.Z``: greater than or equal to ``X.Y.Z``.
- ``<X.Y.Z``: strictly less than ``X.Y.Z``.

Malformed input raises ``ValueError`` (or ``TypeError`` for non-strings).
Resolution is deterministic: matches are de-duplicated and sorted ascending.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "Comparator",
    "Version",
    "VersionRange",
    "filter_satisfying",
    "max_satisfying",
    "parse_range",
    "parse_version",
]

_VERSION_RE = re.compile(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)")
_COMPARATOR_RE = re.compile(r"(\^|~|>=|<)(.*)", re.DOTALL)
_OPERATORS = ("^", "~", ">=", "<")


@dataclass(frozen=True, order=True)
class Version:
    """A strict ``MAJOR.MINOR.PATCH`` release version, ordered numerically."""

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
    """A single range comparator: an operator applied to a version."""

    operator: str
    version: Version

    def __post_init__(self) -> None:
        if self.operator not in _OPERATORS:
            raise ValueError(f"unsupported operator: {self.operator!r}")
        if not isinstance(self.version, Version):
            raise TypeError("version must be a Version")

    def bounds(self) -> tuple[Version | None, Version | None]:
        """Return ``(inclusive_lower, exclusive_upper)``; ``None`` means unbounded."""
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
    """A conjunction of comparators; a version matches when all of them do."""

    comparators: tuple[Comparator, ...]

    def __post_init__(self) -> None:
        if not self.comparators:
            raise ValueError("a range needs at least one comparator")

    def matches(self, version: Version) -> bool:
        return all(comparator.matches(version) for comparator in self.comparators)

    def __str__(self) -> str:
        return " ".join(str(comparator) for comparator in self.comparators)


def parse_version(text: str) -> Version:
    """Parse a strict ``MAJOR.MINOR.PATCH`` string into a ``Version``."""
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
    """Parse whitespace-separated comparators such as ``">=1.2.0 <2.0.0"``."""
    if not isinstance(text, str):
        raise TypeError(f"range must be a str, got {type(text).__name__}")
    tokens = text.split()
    if not tokens:
        raise ValueError("range must not be empty")
    return VersionRange(tuple(_parse_comparator(token) for token in tokens))


def _coerce_range(version_range: VersionRange | str) -> VersionRange:
    if isinstance(version_range, VersionRange):
        return version_range
    return parse_range(version_range)


def filter_satisfying(
    versions: Iterable[str], version_range: VersionRange | str
) -> list[Version]:
    """Return the distinct versions matching ``version_range``, sorted ascending.

    Every candidate is validated, so one malformed version raises ``ValueError``
    even if it would not have matched.
    """
    parsed_range = _coerce_range(version_range)
    candidates = {parse_version(text) for text in versions}
    return sorted(version for version in candidates if parsed_range.matches(version))


def max_satisfying(
    versions: Iterable[str], version_range: VersionRange | str
) -> Version | None:
    """Return the highest version matching ``version_range``, or ``None``."""
    matches = filter_satisfying(versions, version_range)
    return matches[-1] if matches else None
