"""Parse semver ranges and resolve matching release versions (variant d28b-101).

Pure standard library. Versions are strict release versions ``MAJOR.MINOR.PATCH``
(non-negative integers without leading zeros, no prefix, no pre-release or
build metadata). A range is one or more whitespace-separated terms that must
all hold (logical AND):

- ``^X.Y.Z``: compatible with ``X.Y.Z``; the left-most non-zero component is
  fixed (``^1.2.3`` is ``>=1.2.3 <2.0.0``, ``^0.2.3`` is ``>=0.2.3 <0.3.0``,
  ``^0.0.3`` is ``>=0.0.3 <0.0.4``).
- ``~X.Y.Z``: patch-level changes (``~1.2.3`` is ``>=1.2.3 <1.3.0``).
- ``>=X.Y.Z``: at least ``X.Y.Z``.
- ``<X.Y.Z``: strictly below ``X.Y.Z``.

Malformed input raises ``ValueError``; non-string input raises ``TypeError``.
Resolution results are de-duplicated and sorted ascending, independent of the
order of the candidate versions.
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

_NUM = r"(0|[1-9][0-9]*)"
_VERSION_RE = re.compile(rf"{_NUM}\.{_NUM}\.{_NUM}")
_TERM_RE = re.compile(r"(\^|~|>=|<)(.*)", re.DOTALL)
_OPERATORS = (">=", "<")


@dataclass(frozen=True, order=True)
class Version:
    """A release version; instances order numerically by component."""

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
    """A single bound: ``operator`` is ``">="`` or ``"<"``."""

    operator: str
    version: Version

    def __post_init__(self) -> None:
        if self.operator not in _OPERATORS:
            raise ValueError(f"unsupported operator: {self.operator!r}")

    def matches(self, version: Version) -> bool:
        if self.operator == ">=":
            return version >= self.version
        return version < self.version

    def __str__(self) -> str:
        return f"{self.operator}{self.version}"


@dataclass(frozen=True)
class VersionRange:
    """An intersection of comparators; an empty tuple matches nothing."""

    comparators: tuple[Comparator, ...]

    def contains(self, version: Version) -> bool:
        if not self.comparators:
            return False
        return all(c.matches(version) for c in self.comparators)

    def __str__(self) -> str:
        return " ".join(str(c) for c in self.comparators)


def _require_str(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{what} must be a str, got {type(value).__name__}")
    return value


def parse_version(text: str) -> Version:
    """Parse a strict ``MAJOR.MINOR.PATCH`` string."""
    _require_str(text, "version")
    match = _VERSION_RE.fullmatch(text)
    if match is None:
        raise ValueError(f"malformed version: {text!r}")
    major, minor, patch = (int(part) for part in match.groups())
    return Version(major, minor, patch)


def _expand_term(term: str) -> tuple[Comparator, ...]:
    match = _TERM_RE.fullmatch(term)
    if match is None:
        raise ValueError(f"malformed range term: {term!r}")
    operator, rest = match.groups()
    base = parse_version(rest)
    if operator in _OPERATORS:
        return (Comparator(operator, base),)
    if operator == "~":
        upper = Version(base.major, base.minor + 1, 0)
    elif base.major > 0:
        upper = Version(base.major + 1, 0, 0)
    elif base.minor > 0:
        upper = Version(0, base.minor + 1, 0)
    else:
        upper = Version(0, 0, base.patch + 1)
    return (Comparator(">=", base), Comparator("<", upper))


def parse_range(text: str) -> VersionRange:
    """Parse whitespace-separated ``^``, ``~``, ``>=`` and ``<`` terms."""
    _require_str(text, "range")
    terms = text.split()
    if not terms:
        raise ValueError("range must not be empty")
    comparators: list[Comparator] = []
    for term in terms:
        comparators.extend(_expand_term(term))
    return VersionRange(tuple(comparators))


def matching_versions(range_text: str, versions: Iterable[str]) -> list[str]:
    """Return candidates within ``range_text``, de-duplicated and ascending.

    Every candidate is validated, so one malformed version raises even if it
    would not have matched.
    """
    version_range = parse_range(range_text)
    parsed = {parse_version(v) for v in versions}
    return [str(v) for v in sorted(parsed) if version_range.contains(v)]


def max_satisfying(range_text: str, versions: Iterable[str]) -> str | None:
    """Return the highest candidate within ``range_text``, or ``None``."""
    matches = matching_versions(range_text, versions)
    return matches[-1] if matches else None
