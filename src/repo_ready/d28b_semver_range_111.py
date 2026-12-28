"""Parse semver version ranges and resolve matching release versions.

Pure standard library. Versions must be strict ``MAJOR.MINOR.PATCH`` release
numbers (non-negative integers, no leading zeros, no pre-release or build
suffixes). A range is one or more comparators separated by whitespace, all of
which must hold (logical AND). Supported comparators:

- ``^X.Y.Z``: ``>=X.Y.Z`` and below the next incompatible major. For major 0
  the next incompatible step is the minor (``^0.Y.Z`` -> ``<0.(Y+1).0``), and
  for ``^0.0.Z`` it is the patch (``<0.0.(Z+1)``).
- ``~X.Y.Z``: ``>=X.Y.Z`` and ``<X.(Y+1).0``.
- ``>=X.Y.Z``: greater than or equal to.
- ``<X.Y.Z``: strictly less than.

``resolve_versions`` returns the matching versions de-duplicated and sorted in
ascending order, so the result never depends on input order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Union

__all__ = [
    "SemVer",
    "Comparator",
    "VersionRange",
    "parse_version",
    "parse_range",
    "resolve_versions",
    "max_satisfying",
]

_VERSION_RE = re.compile(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)")
_COMPARATOR_RE = re.compile(
    r"\s*(?P<op>\^|~|>=|<)\s*(?P<version>" + _VERSION_RE.pattern + r")\s*"
)
_OPERATORS = ("^", "~", ">=", "<")


@dataclass(frozen=True, order=True)
class SemVer:
    """A strict release version ``major.minor.patch``."""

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
    """One range term: an operator (``^``, ``~``, ``>=``, ``<``) and a bound."""

    operator: str
    version: SemVer

    def __post_init__(self) -> None:
        if type(self.operator) is not str:
            raise TypeError("operator must be a str")
        if self.operator not in _OPERATORS:
            raise ValueError(f"unsupported operator: {self.operator!r}")
        if type(self.version) is not SemVer:
            raise TypeError("version must be a SemVer")

    def matches(self, version: SemVer) -> bool:
        """Return True when ``version`` satisfies this comparator."""
        bound = self.version
        if self.operator == ">=":
            return version >= bound
        if self.operator == "<":
            return version < bound
        if self.operator == "~":
            upper = SemVer(bound.major, bound.minor + 1, 0)
            return bound <= version < upper
        # Caret: keep the left-most non-zero component fixed.
        if bound.major > 0:
            upper = SemVer(bound.major + 1, 0, 0)
        elif bound.minor > 0:
            upper = SemVer(0, bound.minor + 1, 0)
        else:
            upper = SemVer(0, 0, bound.patch + 1)
        return bound <= version < upper


@dataclass(frozen=True)
class VersionRange:
    """A conjunction of comparators; a version matches when all of them do."""

    comparators: tuple[Comparator, ...]

    def __post_init__(self) -> None:
        if type(self.comparators) is not tuple:
            raise TypeError("comparators must be a tuple")
        if not self.comparators:
            raise ValueError("a range needs at least one comparator")
        for comparator in self.comparators:
            if type(comparator) is not Comparator:
                raise TypeError("comparators must contain only Comparator objects")

    def contains(self, version: SemVer) -> bool:
        """Return True when ``version`` satisfies every comparator."""
        if type(version) is not SemVer:
            raise TypeError("version must be a SemVer")
        return all(comparator.matches(version) for comparator in self.comparators)


def parse_version(text: str) -> SemVer:
    """Parse a strict ``MAJOR.MINOR.PATCH`` string into a :class:`SemVer`."""
    if type(text) is not str:
        raise TypeError(f"version must be a str, got {type(text).__name__}")
    match = _VERSION_RE.fullmatch(text)
    if match is None:
        raise ValueError(f"invalid semver version: {text!r}")
    major, minor, patch = (int(part) for part in match.groups())
    return SemVer(major, minor, patch)


def parse_range(text: str) -> VersionRange:
    """Parse a range such as ``"^1.2.0 <2.0.0"`` into a :class:`VersionRange`."""
    if type(text) is not str:
        raise TypeError(f"range must be a str, got {type(text).__name__}")
    comparators: list[Comparator] = []
    pos = 0
    while pos < len(text):
        match = _COMPARATOR_RE.match(text, pos)
        if match is None:
            raise ValueError(f"invalid range syntax at position {pos}: {text!r}")
        comparators.append(
            Comparator(match.group("op"), parse_version(match.group("version")))
        )
        pos = match.end()
    if not comparators:
        raise ValueError("range must not be empty")
    return VersionRange(tuple(comparators))


VersionLike = Union[str, SemVer]


def _coerce_range(spec: object) -> VersionRange:
    if type(spec) is VersionRange:
        return spec
    if type(spec) is str:
        return parse_range(spec)
    raise TypeError(f"range must be a str or VersionRange, got {type(spec).__name__}")


def _coerce_candidates(candidates: object) -> list[SemVer]:
    if isinstance(candidates, (str, bytes)) or not isinstance(candidates, Iterable):
        raise TypeError("candidates must be an iterable of versions")
    result: list[SemVer] = []
    for item in candidates:
        if type(item) is SemVer:
            result.append(item)
        elif type(item) is str:
            result.append(parse_version(item))
        else:
            raise TypeError(
                f"candidate must be a str or SemVer, got {type(item).__name__}"
            )
    return result


def resolve_versions(
    spec: Union[str, VersionRange], candidates: Iterable[VersionLike]
) -> list[SemVer]:
    """Return the candidates satisfying ``spec``, unique and ascending.

    Every candidate is validated, even those that do not match, so malformed
    input is reported rather than silently dropped.
    """
    version_range = _coerce_range(spec)
    parsed = _coerce_candidates(candidates)
    return sorted({v for v in parsed if version_range.contains(v)})


def max_satisfying(
    spec: Union[str, VersionRange], candidates: Iterable[VersionLike]
) -> SemVer | None:
    """Return the highest candidate satisfying ``spec``, or None if none do."""
    matches = resolve_versions(spec, candidates)
    return matches[-1] if matches else None
