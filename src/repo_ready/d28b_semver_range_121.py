"""Parse semver version ranges and resolve matching release versions.

A range is a whitespace- or comma-separated conjunction of comparators:

* ``^X.Y.Z``  compatible with X.Y.Z: ``>=X.Y.Z`` and below the next
  "breaking" version (``<(X+1).0.0`` when X > 0, ``<0.(Y+1).0`` when X == 0
  and Y > 0, ``<0.0.(Z+1)`` otherwise).
* ``~X.Y.Z``  patch-level: ``>=X.Y.Z`` and ``<X.(Y+1).0``.
* ``>=X.Y.Z`` and ``<X.Y.Z``  plain bounds.

Versions must be complete ``MAJOR.MINOR.PATCH`` strings in the SemVer 2.0.0
grammar (optional ``-prerelease`` and ``+build``); a leading ``v`` is rejected.
Precedence follows SemVer 2.0.0 and build metadata is ignored when comparing.

Prerelease versions only satisfy a range when one of its comparators names a
prerelease with the same ``MAJOR.MINOR.PATCH`` (the npm convention), so
``resolve_versions`` returns release versions unless the range opts in.

Results are always sorted ascending by precedence, with build metadata and the
canonical text as tie-breakers, and duplicates are removed, so identical input
always yields identical output.  Only the standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Union

__all__ = [
    "COMPARATOR_OPERATORS",
    "MAX_COMPONENT",
    "MAX_SPEC_LENGTH",
    "MAX_VERSION_LENGTH",
    "Comparator",
    "SemVer",
    "SemverRangeError",
    "VersionRange",
    "max_satisfying",
    "parse_range",
    "parse_version",
    "resolve_versions",
    "satisfies",
]

#: Comparator operators accepted in a range specification.
COMPARATOR_OPERATORS: frozenset[str] = frozenset({"^", "~", ">=", "<"})

#: Largest allowed value for a MAJOR, MINOR or PATCH component.
MAX_COMPONENT = 10**18 - 1

#: Longest accepted version string, in characters.
MAX_VERSION_LENGTH = 256

#: Longest accepted range specification, in characters.
MAX_SPEC_LENGTH = 1024

_NUMERIC_ID = r"0|[1-9][0-9]*"
_ALNUM_ID = r"[0-9]*[A-Za-z-][0-9A-Za-z-]*"
_PRERELEASE_ID = rf"(?:{_NUMERIC_ID}|{_ALNUM_ID})"
_BUILD_ID = r"[0-9A-Za-z-]+"
_CORE = rf"(?P<major>{_NUMERIC_ID})\.(?P<minor>{_NUMERIC_ID})\.(?P<patch>{_NUMERIC_ID})"
_VERSION_RE = re.compile(
    rf"{_CORE}"
    rf"(?:-(?P<pre>{_PRERELEASE_ID}(?:\.{_PRERELEASE_ID})*))?"
    rf"(?:\+(?P<build>{_BUILD_ID}(?:\.{_BUILD_ID})*))?"
)
_PRERELEASE_ID_RE = re.compile(rf"(?:{_PRERELEASE_ID})\Z")
_BUILD_ID_RE = re.compile(rf"(?:{_BUILD_ID})\Z")
_SCAN_RE = re.compile(
    rf"\s*(?P<op>\^|~|>=|<)\s*(?P<ver>[^\s,]+)\s*,?"
)


class SemverRangeError(ValueError):
    """Raised for malformed version strings or range specifications."""


def _check_component(name: str, value: object) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    if value < 0 or value > MAX_COMPONENT:
        raise SemverRangeError(f"{name} must be between 0 and {MAX_COMPONENT}, got {value}")
    return value


def _check_identifiers(name: str, values: object, pattern: re.Pattern[str]) -> tuple[str, ...]:
    if not isinstance(values, tuple):
        raise TypeError(f"{name} must be a tuple of str, not {type(values).__name__}")
    for item in values:
        if not isinstance(item, str):
            raise TypeError(f"{name} items must be str, not {type(item).__name__}")
        if len(item) > MAX_VERSION_LENGTH or not pattern.match(item):
            raise SemverRangeError(f"invalid {name} identifier: {item!r}")
    return values


@dataclass(frozen=True)
class SemVer:
    """An immutable, validated SemVer 2.0.0 version."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _check_component("major", self.major)
        _check_component("minor", self.minor)
        _check_component("patch", self.patch)
        _check_identifiers("prerelease", self.prerelease, _PRERELEASE_ID_RE)
        _check_identifiers("build", self.build, _BUILD_ID_RE)

    @property
    def is_prerelease(self) -> bool:
        return bool(self.prerelease)

    def core(self) -> tuple[int, int, int]:
        return (self.major, self.minor, self.patch)

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text

    def _precedence_key(self) -> tuple[object, ...]:
        core = self.core()
        if not self.prerelease:
            return (core, 1, ())
        ids: list[tuple[int, int, str]] = []
        for item in self.prerelease:
            if item.isdigit():
                ids.append((0, int(item), ""))
            else:
                ids.append((1, 0, item))
        return (core, 0, tuple(ids))

    def sort_key(self) -> tuple[object, ...]:
        """Total ordering: SemVer precedence, then build metadata, then text."""
        return (self._precedence_key(), self.build, str(self))


@dataclass(frozen=True)
class Comparator:
    """A single ``>=`` or ``<`` bound on a version."""

    operator: str
    version: SemVer

    def __post_init__(self) -> None:
        if not isinstance(self.operator, str):
            raise TypeError(f"operator must be str, not {type(self.operator).__name__}")
        if self.operator not in (">=", "<"):
            raise SemverRangeError(f"unsupported comparator operator: {self.operator!r}")
        if not isinstance(self.version, SemVer):
            raise TypeError(f"version must be SemVer, not {type(self.version).__name__}")

    def matches(self, version: SemVer) -> bool:
        key = version._precedence_key()
        bound = self.version._precedence_key()
        if self.operator == ">=":
            return key >= bound
        return key < bound


@dataclass(frozen=True)
class VersionRange:
    """A conjunction of bounds parsed from a range specification."""

    source: str
    comparators: tuple[Comparator, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.source, str):
            raise TypeError(f"source must be str, not {type(self.source).__name__}")
        if not isinstance(self.comparators, tuple):
            raise TypeError("comparators must be a tuple")
        if not self.comparators:
            raise SemverRangeError("a version range needs at least one comparator")
        for comparator in self.comparators:
            if not isinstance(comparator, Comparator):
                raise TypeError("comparators items must be Comparator")

    def allows_prerelease_of(self, version: SemVer) -> bool:
        """True when a comparator names a prerelease with the same core version."""
        return any(
            c.version.prerelease and c.version.core() == version.core()
            for c in self.comparators
        )

    def matches(self, version: SemVer) -> bool:
        if not isinstance(version, SemVer):
            raise TypeError(f"version must be SemVer, not {type(version).__name__}")
        if version.prerelease and not self.allows_prerelease_of(version):
            return False
        return all(c.matches(version) for c in self.comparators)


def parse_version(text: str) -> SemVer:
    """Parse a complete ``MAJOR.MINOR.PATCH[-pre][+build]`` string."""
    if not isinstance(text, str):
        raise TypeError(f"version must be str, not {type(text).__name__}")
    if not text or len(text) > MAX_VERSION_LENGTH:
        raise SemverRangeError(f"version must be 1..{MAX_VERSION_LENGTH} characters: {text!r}")
    match = _VERSION_RE.fullmatch(text)
    if match is None:
        raise SemverRangeError(f"malformed semver version: {text!r}")
    pre = match.group("pre")
    build = match.group("build")
    return SemVer(
        major=int(match.group("major")),
        minor=int(match.group("minor")),
        patch=int(match.group("patch")),
        prerelease=tuple(pre.split(".")) if pre else (),
        build=tuple(build.split(".")) if build else (),
    )


def _bounds_for(op: str, version: SemVer) -> tuple[Comparator, ...]:
    major, minor, patch = version.core()
    lower = Comparator(">=", version)
    if op == ">=":
        return (lower,)
    if op == "<":
        return (Comparator("<", version),)
    if op == "~":
        upper = SemVer(major, minor + 1, 0)
        return (lower, Comparator("<", upper))
    # op == "^"
    if major > 0:
        upper = SemVer(major + 1, 0, 0)
    elif minor > 0:
        upper = SemVer(0, minor + 1, 0)
    else:
        upper = SemVer(0, 0, patch + 1)
    return (lower, Comparator("<", upper))


def parse_range(spec: str) -> VersionRange:
    """Parse a range such as ``">=1.2.0 <2.0.0"`` or ``"^1.2.3"``.

    Comparators may be separated by whitespace or commas.  Empty specs, bare
    versions without an operator, unknown operators and trailing garbage are
    rejected with :class:`SemverRangeError`.
    """
    if not isinstance(spec, str):
        raise TypeError(f"range spec must be str, not {type(spec).__name__}")
    if len(spec) > MAX_SPEC_LENGTH:
        raise SemverRangeError(f"range spec longer than {MAX_SPEC_LENGTH} characters")
    if not spec.strip():
        raise SemverRangeError("range spec must not be empty")

    if spec.rstrip().endswith(","):
        raise SemverRangeError("range spec must not end with a comma")
    comparators: list[Comparator] = []
    pos = 0
    while spec[pos:].strip():
        match = _SCAN_RE.match(spec, pos)
        if match is None:
            raise SemverRangeError(f"malformed range near position {pos}: {spec!r}")
        version = parse_version(match.group("ver"))
        comparators.extend(_bounds_for(match.group("op"), version))
        pos = match.end()
    if not comparators:
        raise SemverRangeError("range spec must not be empty")
    return VersionRange(source=spec, comparators=tuple(comparators))


RangeLike = Union[str, VersionRange]
VersionLike = Union[str, SemVer]


def _as_range(spec: RangeLike) -> VersionRange:
    if isinstance(spec, VersionRange):
        return spec
    if isinstance(spec, str):
        return parse_range(spec)
    raise TypeError(f"range must be str or VersionRange, not {type(spec).__name__}")


def _as_version(item: VersionLike) -> SemVer:
    if isinstance(item, SemVer):
        return item
    if isinstance(item, str):
        return parse_version(item)
    raise TypeError(f"candidate must be str or SemVer, not {type(item).__name__}")


def satisfies(version: VersionLike, spec: RangeLike) -> bool:
    """Return True when ``version`` lies inside the range ``spec``."""
    return _as_range(spec).matches(_as_version(version))


def resolve_versions(spec: RangeLike, candidates: Iterable[VersionLike]) -> tuple[SemVer, ...]:
    """Return the unique candidates matching ``spec``, sorted ascending.

    ``candidates`` must be an iterable of ``str`` or ``SemVer``; a bare string
    is rejected rather than iterated character by character.  Every candidate
    is validated, even those that do not match.
    """
    if isinstance(candidates, (str, bytes)) or not isinstance(candidates, Iterable):
        raise TypeError("candidates must be an iterable of versions, not a single string")
    version_range = _as_range(spec)
    unique: dict[str, SemVer] = {}
    for item in candidates:
        version = _as_version(item)
        if version_range.matches(version):
            unique.setdefault(str(version), version)
    return tuple(sorted(unique.values(), key=lambda v: v.sort_key()))


def max_satisfying(spec: RangeLike, candidates: Iterable[VersionLike]) -> SemVer | None:
    """Return the highest matching candidate, or ``None`` when none match."""
    matches = resolve_versions(spec, candidates)
    return matches[-1] if matches else None
