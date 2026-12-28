"""Parse semver version ranges and resolve matching release versions.

Pure standard library.  Supported range syntax is a whitespace-separated AND
of comparators, each one of:

- ``^X.Y.Z``: ``>=X.Y.Z`` and below the next increment of the left-most
  non-zero component (``^1.2.3`` is ``<2.0.0``, ``^0.2.3`` is ``<0.3.0``,
  ``^0.0.3`` is ``<0.0.4``);
- ``~X.Y.Z``: ``>=X.Y.Z`` and ``<X.(Y+1).0``;
- ``>=X.Y.Z`` and ``<X.Y.Z``.

Versions must be full ``MAJOR.MINOR.PATCH`` semver strings with optional
``-prerelease`` and ``+build`` parts.  Numeric identifiers may not have leading
zeros.  Build metadata is ignored when versions are compared, but it is kept
as a final tie-breaker so that ordering stays deterministic.

Resolution only considers release versions (no prerelease part).  Results are
sorted ascending by semver precedence.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "OPERATORS",
    "Comparator",
    "SemVer",
    "SemverRange",
    "max_satisfying",
    "parse_range",
    "parse_version",
    "resolve_versions",
    "satisfies",
]

OPERATORS = ("^", "~", ">=", "<")

_DIGITS = frozenset("0123456789")
_IDENT_CHARS = frozenset("0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ-")


def _check_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")
    return value


def _check_idents(name: str, values: object, *, numeric_no_leading_zero: bool) -> tuple[str, ...]:
    if not isinstance(values, tuple):
        raise TypeError(f"{name} must be a tuple of str, not {type(values).__name__}")
    for ident in values:
        if not isinstance(ident, str):
            raise TypeError(f"{name} entries must be str, not {type(ident).__name__}")
        if not ident or not set(ident) <= _IDENT_CHARS:
            raise ValueError(f"invalid identifier in {name}: {ident!r}")
        if numeric_no_leading_zero and set(ident) <= _DIGITS and len(ident) > 1 and ident[0] == "0":
            raise ValueError(f"numeric identifier with leading zero in {name}: {ident!r}")
    return values


@dataclass(frozen=True)
class SemVer:
    """An immutable semver version."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _check_int("major", self.major)
        _check_int("minor", self.minor)
        _check_int("patch", self.patch)
        _check_idents("prerelease", self.prerelease, numeric_no_leading_zero=True)
        _check_idents("build", self.build, numeric_no_leading_zero=False)

    @property
    def is_release(self) -> bool:
        """True when the version has no prerelease part."""
        return not self.prerelease

    def core(self) -> tuple[int, int, int]:
        return (self.major, self.minor, self.patch)

    def precedence_key(self) -> tuple[object, ...]:
        """Key ordering versions by semver precedence, ignoring build metadata."""
        if self.prerelease:
            pre: tuple[object, ...] = (0, tuple(
                (0, int(i), "") if set(i) <= _DIGITS else (1, 0, i) for i in self.prerelease
            ))
        else:
            pre = (1,)
        return (self.major, self.minor, self.patch, pre)

    def sort_key(self) -> tuple[object, ...]:
        """Total ordering key: precedence first, then build metadata."""
        return (self.precedence_key(), self.build)

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text


def _split_identifiers(text: str, field: str) -> tuple[str, ...]:
    if text == "":
        raise ValueError(f"empty {field} in version")
    return tuple(text.split("."))


def parse_version(text: object) -> SemVer:
    """Parse ``MAJOR.MINOR.PATCH[-pre][+build]`` into a :class:`SemVer`."""
    if not isinstance(text, str):
        raise TypeError(f"version must be a str, not {type(text).__name__}")
    value = text
    build: tuple[str, ...] = ()
    if "+" in value:
        value, build_text = value.split("+", 1)
        build = _split_identifiers(build_text, "build metadata")
    prerelease: tuple[str, ...] = ()
    if "-" in value:
        value, pre_text = value.split("-", 1)
        prerelease = _split_identifiers(pre_text, "prerelease")
    parts = value.split(".")
    if len(parts) != 3:
        raise ValueError(f"version must be MAJOR.MINOR.PATCH, got {text!r}")
    numbers: list[int] = []
    for part in parts:
        if part == "" or not set(part) <= _DIGITS:
            raise ValueError(f"invalid numeric component in version {text!r}")
        if len(part) > 1 and part[0] == "0":
            raise ValueError(f"leading zero in version {text!r}")
        numbers.append(int(part))
    return SemVer(numbers[0], numbers[1], numbers[2], prerelease, build)


@dataclass(frozen=True)
class Comparator:
    """One range clause: an operator applied to a version."""

    op: str
    version: SemVer

    def __post_init__(self) -> None:
        if not isinstance(self.op, str):
            raise TypeError(f"op must be a str, not {type(self.op).__name__}")
        if self.op not in OPERATORS:
            raise ValueError(f"unsupported operator {self.op!r}")
        if not isinstance(self.version, SemVer):
            raise TypeError(f"version must be a SemVer, not {type(self.version).__name__}")

    def matches(self, version: SemVer) -> bool:
        key = version.precedence_key()
        if self.op == ">=":
            return key >= self.version.precedence_key()
        if self.op == "<":
            return key < self.version.precedence_key()
        if self.op == "~":
            upper = SemVer(self.version.major, self.version.minor + 1, 0)
            return self.version.precedence_key() <= key < upper.precedence_key()
        # caret
        v = self.version
        if v.major > 0:
            upper = SemVer(v.major + 1, 0, 0)
        elif v.minor > 0:
            upper = SemVer(0, v.minor + 1, 0)
        else:
            upper = SemVer(0, 0, v.patch + 1)
        return v.precedence_key() <= key < upper.precedence_key()


@dataclass(frozen=True)
class SemverRange:
    """A conjunction of comparators, all of which must hold."""

    comparators: tuple[Comparator, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.comparators, tuple):
            raise TypeError("comparators must be a tuple of Comparator")
        if not self.comparators:
            raise ValueError("a range needs at least one comparator")
        for comp in self.comparators:
            if not isinstance(comp, Comparator):
                raise TypeError(f"comparators must hold Comparator, not {type(comp).__name__}")

    def satisfies(self, version: SemVer) -> bool:
        if not isinstance(version, SemVer):
            raise TypeError(f"version must be a SemVer, not {type(version).__name__}")
        return all(comp.matches(version) for comp in self.comparators)


def parse_range(text: object) -> SemverRange:
    """Parse a range string such as ``">=1.2.0 <2.0.0"`` or ``"^1.2.3"``."""
    if not isinstance(text, str):
        raise TypeError(f"range must be a str, not {type(text).__name__}")
    tokens = text.split()
    if not tokens:
        raise ValueError("range must not be empty")
    comparators: list[Comparator] = []
    for token in tokens:
        op = next((o for o in OPERATORS if token.startswith(o)), None)
        if op is None:
            raise ValueError(f"range token must start with one of {OPERATORS}: {token!r}")
        comparators.append(Comparator(op, parse_version(token[len(op):])))
    return SemverRange(tuple(comparators))


def _as_range(range_: object) -> SemverRange:
    if isinstance(range_, SemverRange):
        return range_
    return parse_range(range_)


def _as_version(candidate: object) -> SemVer:
    if isinstance(candidate, SemVer):
        return candidate
    return parse_version(candidate)


def satisfies(version: object, range_: object) -> bool:
    """True when ``version`` (str or SemVer) satisfies ``range_`` (str or SemverRange)."""
    return _as_range(range_).satisfies(_as_version(version))


def resolve_versions(range_: object, candidates: object) -> tuple[SemVer, ...]:
    """Return the sorted, de-duplicated release versions matching ``range_``.

    ``candidates`` must be an iterable (not a str or bytes) of version strings or
    :class:`SemVer` values.  Prerelease candidates are never returned.
    """
    if isinstance(candidates, (str, bytes)) or not isinstance(candidates, Iterable):
        raise TypeError("candidates must be an iterable of versions, not " + type(candidates).__name__)
    parsed_range = _as_range(range_)
    matches = {
        version
        for version in (_as_version(c) for c in candidates)
        if version.is_release and parsed_range.satisfies(version)
    }
    return tuple(sorted(matches, key=SemVer.sort_key))


def max_satisfying(range_: object, candidates: object) -> SemVer | None:
    """Return the highest release version matching ``range_``, or None."""
    resolved = resolve_versions(range_, candidates)
    return resolved[-1] if resolved else None
