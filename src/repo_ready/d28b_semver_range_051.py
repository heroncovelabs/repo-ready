"""Parse semver version ranges and resolve matching release versions.

Pure standard library.  A range is one or more comparators separated by
whitespace or commas; all comparators must hold (logical AND).  Supported
operators:

- ``^X.Y.Z``: ``>=X.Y.Z`` and below the next breaking bump, i.e. ``<(X+1).0.0``
  when ``X > 0``, ``<0.(Y+1).0`` when ``X == 0 < Y``, else ``<0.0.(Z+1)``;
- ``~X.Y.Z``: ``>=X.Y.Z`` and ``<X.(Y+1).0``;
- ``>=X.Y.Z``: at least ``X.Y.Z``;
- ``<X.Y.Z``: strictly below ``X.Y.Z``.

Only release versions written as strict ``MAJOR.MINOR.PATCH`` (no leading
zeros, no ``v`` prefix, no pre-release or build suffix) are accepted.
Malformed input raises ``ValueError``; wrongly typed input raises ``TypeError``.

:func:`resolve_versions` returns the matching versions sorted ascending and
without duplicates, so the output is deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "OPERATORS",
    "Comparator",
    "SemverRange",
    "Version",
    "parse_range",
    "parse_version",
    "resolve_versions",
]

OPERATORS: tuple[str, ...] = ("^", "~", ">=", "<")

_VERSION_RE = re.compile(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)")
_SEPARATOR_RE = re.compile(r"[\s,]+")


@dataclass(frozen=True, order=True)
class Version:
    """A release version ``major.minor.patch``; ordering is semver ordering."""

    major: int
    minor: int
    patch: int

    def __post_init__(self) -> None:
        for name in ("major", "minor", "patch"):
            value = getattr(self, name)
            if type(value) is not int:
                raise TypeError(f"{name} must be an int, got {type(value).__name__}")
            if value < 0:
                raise ValueError(f"{name} must be non-negative, got {value}")

    def __str__(self) -> str:
        return f"{self.major}.{self.minor}.{self.patch}"


@dataclass(frozen=True)
class Comparator:
    """One operator applied to one version, e.g. ``^1.2.3``."""

    operator: str
    version: Version

    def __post_init__(self) -> None:
        if self.operator not in OPERATORS:
            raise ValueError(f"unsupported operator: {self.operator!r}")
        if not isinstance(self.version, Version):
            raise TypeError("version must be a Version")

    def matches(self, version: Version) -> bool:
        """Return True if ``version`` satisfies this comparator."""
        if not isinstance(version, Version):
            raise TypeError("version must be a Version")
        base = self.version
        if self.operator == ">=":
            return version >= base
        if self.operator == "<":
            return version < base
        if self.operator == "~":
            upper = Version(base.major, base.minor + 1, 0)
        elif base.major > 0:
            upper = Version(base.major + 1, 0, 0)
        elif base.minor > 0:
            upper = Version(0, base.minor + 1, 0)
        else:
            upper = Version(0, 0, base.patch + 1)
        return base <= version < upper


@dataclass(frozen=True)
class SemverRange:
    """A conjunction of comparators; a version matches when all of them hold."""

    comparators: tuple[Comparator, ...]

    def __post_init__(self) -> None:
        if not self.comparators:
            raise ValueError("a range needs at least one comparator")

    def matches(self, version: Version) -> bool:
        """Return True if ``version`` satisfies every comparator."""
        return all(comparator.matches(version) for comparator in self.comparators)


def parse_version(text: str) -> Version:
    """Parse a strict ``MAJOR.MINOR.PATCH`` release version."""
    if not isinstance(text, str):
        raise TypeError(f"version must be a str, got {type(text).__name__}")
    match = _VERSION_RE.fullmatch(text)
    if match is None:
        raise ValueError(f"not a release version: {text!r}")
    major, minor, patch = (int(part) for part in match.groups())
    return Version(major, minor, patch)


def parse_range(text: str) -> SemverRange:
    """Parse a range such as ``">=1.2.0 <2.0.0"`` or ``"^1.2.3, ~1.2.3"``."""
    if not isinstance(text, str):
        raise TypeError(f"range must be a str, got {type(text).__name__}")
    stripped = text.strip()
    if not stripped:
        raise ValueError("empty range")
    comparators: list[Comparator] = []
    for token in _SEPARATOR_RE.split(stripped):
        if not token:
            continue
        operator = next((op for op in OPERATORS if token.startswith(op)), None)
        if operator is None:
            raise ValueError(f"missing or unsupported operator in {token!r}")
        comparators.append(Comparator(operator, parse_version(token[len(operator):])))
    if not comparators:
        raise ValueError(f"no comparators in range {text!r}")
    return SemverRange(tuple(comparators))


def resolve_versions(
    version_range: SemverRange | str,
    candidates: Iterable[Version | str],
) -> tuple[Version, ...]:
    """Return the candidates matching ``version_range``, ascending and unique.

    ``candidates`` may hold :class:`Version` objects or strict version strings;
    any other item, or a bare string instead of an iterable, is rejected.
    """
    if isinstance(version_range, str):
        resolved = parse_range(version_range)
    elif isinstance(version_range, SemverRange):
        resolved = version_range
    else:
        raise TypeError("version_range must be a SemverRange or a str")
    if isinstance(candidates, str):
        raise TypeError("candidates must be an iterable of versions, not a str")
    versions: set[Version] = set()
    for item in candidates:
        if isinstance(item, Version):
            versions.add(item)
        elif isinstance(item, str):
            versions.add(parse_version(item))
        else:
            raise TypeError(f"candidate must be a Version or str, got {type(item).__name__}")
    return tuple(sorted(v for v in versions if resolved.matches(v)))
