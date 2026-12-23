"""Semantic version parsing and range matching.

Pure standard library. Versions follow SemVer 2.0.0 (``MAJOR.MINOR.PATCH``
with optional ``-prerelease`` and ``+build`` parts; a single leading ``v`` is
tolerated). Ranges are one or more whitespace-separated comparators that must
all hold:

- ``1.2.3`` or ``=1.2.3``: exact precedence match (build metadata ignored).
- ``>=1.2.3`` / ``<=1.2.3``: inclusive lower / upper bound.
- ``~1.2.3``: patch-level changes, ``>=1.2.3 <1.3.0-0``.
- ``^1.2.3``: changes that keep the left-most non-zero component, e.g.
  ``^1.2.3`` is ``>=1.2.3 <2.0.0-0``, ``^0.2.3`` is ``>=0.2.3 <0.3.0-0`` and
  ``^0.0.3`` is ``>=0.0.3 <0.0.4-0``.

Upper bounds of ``~`` and ``^`` use the ``-0`` prerelease (the lowest possible
precedence for that release), so ``^1.2.3`` does not match ``2.0.0-alpha``.

Ordering is deterministic: ``compare_versions`` implements SemVer precedence,
and ``sort_versions`` breaks precedence ties by build metadata so equal inputs
always produce the same output order. Malformed input raises ``SemverError``;
values of the wrong type raise ``TypeError``.
"""

from __future__ import annotations

import functools
import re
from dataclasses import dataclass
from typing import Iterable, Union

__all__ = [
    "Comparator",
    "SemverError",
    "Version",
    "VersionRange",
    "compare_versions",
    "filter_satisfying",
    "max_satisfying",
    "parse_range",
    "parse_version",
    "satisfies",
    "sort_versions",
]

_VERSION_RE = re.compile(
    r"^v?(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)"
    r"(?:-([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?"
    r"(?:\+([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?$"
)
_OPERATORS = (">=", "<=", "^", "~", "=")
_COMPARATOR_OPS = ("=", ">=", "<=", "<")

PrereleaseId = Union[int, str]


class SemverError(ValueError):
    """Raised when a version or range string is malformed."""


@functools.total_ordering
@dataclass(frozen=True)
class Version:
    """A parsed semantic version."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[PrereleaseId, ...] = ()
    build: tuple[str, ...] = ()

    @property
    def precedence_key(self) -> tuple:
        """Key implementing SemVer precedence (build metadata ignored)."""
        pre_key = tuple(
            (0, ident, "") if isinstance(ident, int) else (1, 0, ident)
            for ident in self.prerelease
        )
        return (self.major, self.minor, self.patch, not self.prerelease, pre_key)

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return (self.precedence_key, self.build) < (other.precedence_key, other.build)

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(str(ident) for ident in self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text


@dataclass(frozen=True)
class Comparator:
    """A single bound: ``op`` is one of ``=``, ``>=``, ``<=`` or ``<``."""

    op: str
    version: Version

    def __post_init__(self) -> None:
        if self.op not in _COMPARATOR_OPS:
            raise SemverError(f"unsupported comparator operator: {self.op!r}")

    def test(self, version: Version) -> bool:
        cmp = compare_versions(version, self.version)
        if self.op == "=":
            return cmp == 0
        if self.op == ">=":
            return cmp >= 0
        if self.op == "<=":
            return cmp <= 0
        return cmp < 0


@dataclass(frozen=True)
class VersionRange:
    """A conjunction of comparators; a version matches when all hold."""

    comparators: tuple[Comparator, ...]

    def test(self, version: Version) -> bool:
        return all(comparator.test(version) for comparator in self.comparators)


VersionLike = Union[str, Version]
RangeLike = Union[str, VersionRange]


def _parse_prerelease_id(ident: str, text: str) -> PrereleaseId:
    if not ident.isdigit():
        return ident
    if len(ident) > 1 and ident.startswith("0"):
        raise SemverError(f"numeric prerelease identifier has leading zero: {text!r}")
    return int(ident)


def parse_version(text: str) -> Version:
    """Parse a SemVer string such as ``1.2.3-rc.1+build.5``."""
    if not isinstance(text, str):
        raise TypeError(f"version must be a str, got {type(text).__name__}")
    match = _VERSION_RE.match(text)
    if match is None:
        raise SemverError(f"invalid semantic version: {text!r}")
    major, minor, patch, pre, build = match.groups()
    prerelease = tuple(_parse_prerelease_id(ident, text) for ident in pre.split(".")) if pre else ()
    return Version(
        major=int(major),
        minor=int(minor),
        patch=int(patch),
        prerelease=prerelease,
        build=tuple(build.split(".")) if build else (),
    )


def _coerce_version(value: VersionLike) -> Version:
    if isinstance(value, Version):
        return value
    return parse_version(value)


def compare_versions(left: VersionLike, right: VersionLike) -> int:
    """Return -1, 0 or 1 according to SemVer precedence."""
    left_key = _coerce_version(left).precedence_key
    right_key = _coerce_version(right).precedence_key
    return (left_key > right_key) - (left_key < right_key)


def _expand_term(term: str) -> list[Comparator]:
    op = next((prefix for prefix in _OPERATORS if term.startswith(prefix)), None)
    version_text = term[len(op):] if op else term
    try:
        version = parse_version(version_text)
    except SemverError as exc:
        raise SemverError(f"invalid range term {term!r}: {exc}") from None
    if op is None or op == "=":
        return [Comparator("=", version)]
    if op in (">=", "<="):
        return [Comparator(op, version)]
    if op == "~":
        upper = Version(version.major, version.minor + 1, 0, (0,))
    elif version.major > 0:
        upper = Version(version.major + 1, 0, 0, (0,))
    elif version.minor > 0:
        upper = Version(0, version.minor + 1, 0, (0,))
    else:
        upper = Version(0, 0, version.patch + 1, (0,))
    return [Comparator(">=", version), Comparator("<", upper)]


def parse_range(text: str) -> VersionRange:
    """Parse a range such as ``^1.2.3`` or ``>=1.0.0 <=2.0.0``."""
    if not isinstance(text, str):
        raise TypeError(f"range must be a str, got {type(text).__name__}")
    terms = text.split()
    if not terms:
        raise SemverError("range must not be empty")
    comparators: list[Comparator] = []
    for term in terms:
        comparators.extend(_expand_term(term))
    return VersionRange(tuple(comparators))


def _coerce_range(value: RangeLike) -> VersionRange:
    if isinstance(value, VersionRange):
        return value
    return parse_range(value)


def satisfies(version: VersionLike, range_spec: RangeLike) -> bool:
    """Return True when ``version`` matches every comparator of ``range_spec``."""
    return _coerce_range(range_spec).test(_coerce_version(version))


def sort_versions(versions: Iterable[VersionLike]) -> list[Version]:
    """Return versions ascending by precedence, ties broken by build metadata."""
    return sorted(_coerce_version(version) for version in versions)


def filter_satisfying(versions: Iterable[VersionLike], range_spec: RangeLike) -> list[Version]:
    """Return the matching versions, sorted ascending."""
    parsed_range = _coerce_range(range_spec)
    return [version for version in sort_versions(versions) if parsed_range.test(version)]


def max_satisfying(versions: Iterable[VersionLike], range_spec: RangeLike) -> Version | None:
    """Return the highest matching version, or ``None`` when nothing matches."""
    matches = filter_satisfying(versions, range_spec)
    return matches[-1] if matches else None
