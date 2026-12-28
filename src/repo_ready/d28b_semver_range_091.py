"""Parse semver version ranges and resolve matching releases deterministically.

Pure standard library.  Versions must be strict semver 2.0.0 strings
``MAJOR.MINOR.PATCH[-PRERELEASE][+BUILD]``.  Ranges are whitespace- or
comma-separated comparators, all of which must hold (logical AND):

- ``^X.Y.Z``: ``>=X.Y.Z <(X+1).0.0``; for ``0.Y.Z`` the upper bound is
  ``0.(Y+1).0``, and for ``0.0.Z`` it is ``0.0.(Z+1)``.
- ``~X.Y.Z``: ``>=X.Y.Z <X.(Y+1).0``.
- ``>=X.Y.Z`` and ``<X.Y.Z``: plain bounds.

A pre-release candidate matches only when some comparator of the range is a
pre-release on the same ``MAJOR.MINOR.PATCH`` (the npm convention).  Build
metadata is ignored for precedence.

Malformed text raises :class:`ValueError`; values of the wrong type raise
:class:`TypeError`.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Union

__all__ = [
    "Comparator",
    "Version",
    "VersionRange",
    "max_satisfying",
    "parse_range",
    "parse_version",
    "resolve",
    "satisfies",
]

MAX_TEXT_LENGTH = 256

_IDENT = r"[0-9A-Za-z-]+"
_VERSION_RE = re.compile(
    r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)"
    r"(?:-(" + _IDENT + r"(?:\." + _IDENT + r")*))?"
    r"(?:\+(" + _IDENT + r"(?:\." + _IDENT + r")*))?"
)
_NUMERIC_RE = re.compile(r"0|[1-9][0-9]*")
_OPERATORS = (">=", "^", "~", "<")
_SEPARATOR_RE = re.compile(r"[\s,]+")


@dataclass(frozen=True)
class Version:
    """A parsed semver version; ``prerelease`` and ``build`` are identifier tuples."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("major", "minor", "patch"):
            value = getattr(self, name)
            if type(value) is not int:
                raise TypeError(f"{name} must be an int, not {type(value).__name__}")
            if value < 0:
                raise ValueError(f"{name} must be non-negative, got {value}")
        for name in ("prerelease", "build"):
            value = getattr(self, name)
            if type(value) is not tuple or not all(type(i) is str for i in value):
                raise TypeError(f"{name} must be a tuple of str")
            for ident in value:
                if not re.fullmatch(_IDENT, ident):
                    raise ValueError(f"invalid {name} identifier: {ident!r}")
        for ident in self.prerelease:
            if ident.isdigit() and not _NUMERIC_RE.fullmatch(ident):
                raise ValueError(f"numeric prerelease identifier has leading zero: {ident!r}")

    @property
    def core(self) -> tuple[int, int, int]:
        return (self.major, self.minor, self.patch)

    def precedence_key(self) -> tuple:
        """Sort key implementing semver precedence (build metadata ignored)."""
        if not self.prerelease:
            pre: tuple = (1, ())
        else:
            pre = (0, tuple((0, int(i), "") if i.isdigit() else (1, 0, i) for i in self.prerelease))
        return (self.core, pre)

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text


@dataclass(frozen=True)
class Comparator:
    """A single atomic bound: ``operator`` is ``">="`` or ``"<"``."""

    operator: str
    version: Version

    def __post_init__(self) -> None:
        if self.operator not in (">=", "<"):
            raise ValueError(f"unsupported comparator operator: {self.operator!r}")
        if type(self.version) is not Version:
            raise TypeError("version must be a Version")

    def matches(self, version: Version) -> bool:
        if self.operator == ">=":
            return version.precedence_key() >= self.version.precedence_key()
        return version.precedence_key() < self.version.precedence_key()


@dataclass(frozen=True)
class VersionRange:
    """A conjunction of atomic comparators, parsed from ``text``."""

    text: str
    comparators: tuple[Comparator, ...] = field(default=())

    def __post_init__(self) -> None:
        if type(self.text) is not str:
            raise TypeError("text must be a str")
        if type(self.comparators) is not tuple or not all(
            type(c) is Comparator for c in self.comparators
        ):
            raise TypeError("comparators must be a tuple of Comparator")
        if not self.comparators:
            raise ValueError("a range needs at least one comparator")

    def satisfies(self, version: Version) -> bool:
        if type(version) is not Version:
            raise TypeError("version must be a Version")
        if version.prerelease and not any(
            c.version.prerelease and c.version.core == version.core for c in self.comparators
        ):
            return False
        return all(c.matches(version) for c in self.comparators)


def _check_text(value: object, what: str) -> str:
    if type(value) is not str:
        raise TypeError(f"{what} must be a str, not {type(value).__name__}")
    if not value:
        raise ValueError(f"{what} must not be empty")
    if len(value) > MAX_TEXT_LENGTH:
        raise ValueError(f"{what} is longer than {MAX_TEXT_LENGTH} characters")
    return value


def _split_version(text: str) -> Version:
    match = _VERSION_RE.fullmatch(text)
    if match is None:
        raise ValueError(f"not a semver version: {text!r}")
    major, minor, patch, pre, build = match.groups()
    prerelease = tuple(pre.split(".")) if pre else ()
    build_ids = tuple(build.split(".")) if build else ()
    return Version(int(major), int(minor), int(patch), prerelease, build_ids)


def parse_version(text: str) -> Version:
    """Parse a strict semver version string such as ``"1.2.3-rc.1+build.5"``."""
    return _split_version(_check_text(text, "version"))


def _expand(operator: str, base: Version) -> tuple[Comparator, ...]:
    lower = Comparator(">=", base)
    if operator == ">=":
        return (lower,)
    if operator == "<":
        return (Comparator("<", base),)
    if operator == "~":
        upper = Version(base.major, base.minor + 1, 0)
    else:  # caret
        if base.major > 0:
            upper = Version(base.major + 1, 0, 0)
        elif base.minor > 0:
            upper = Version(0, base.minor + 1, 0)
        else:
            upper = Version(0, 0, base.patch + 1)
    return (lower, Comparator("<", upper))


def parse_range(text: str) -> VersionRange:
    """Parse a range such as ``"^1.2.3 <1.9.0"`` or ``">=1.0.0, <2.0.0"``."""
    raw = _check_text(text, "range")
    tokens = [t for t in _SEPARATOR_RE.split(raw.strip()) if t != ""]
    if not tokens:
        raise ValueError("range contains no comparators")
    comparators: list[Comparator] = []
    for token in tokens:
        operator = next((op for op in _OPERATORS if token.startswith(op)), None)
        if operator is None:
            raise ValueError(f"comparator must start with one of {_OPERATORS}: {token!r}")
        comparators.extend(_expand(operator, _split_version(token[len(operator):])))
    return VersionRange(text=raw, comparators=tuple(comparators))


RangeLike = Union[str, VersionRange]


def _as_range(value: RangeLike) -> VersionRange:
    if type(value) is VersionRange:
        return value
    return parse_range(value)


def _as_version(value: object) -> Version:
    if type(value) is Version:
        return value
    if type(value) is str:
        return parse_version(value)
    raise TypeError(f"candidate must be a str or Version, not {type(value).__name__}")


def satisfies(version: Union[str, Version], range_: RangeLike) -> bool:
    """Return whether ``version`` lies inside ``range_``."""
    return _as_range(range_).satisfies(_as_version(version))


def resolve(range_: RangeLike, candidates: Iterable[Union[str, Version]]) -> tuple[Version, ...]:
    """Return the matching candidates, unique and sorted ascending.

    Ties in precedence (differing only in build metadata) are broken by the
    build identifiers, so the order is fully deterministic.
    """
    parsed_range = _as_range(range_)
    if isinstance(candidates, (str, bytes, Version)) or not isinstance(candidates, Iterable):
        raise TypeError("candidates must be an iterable of str or Version")
    matches = {
        _as_version(c) for c in candidates
    }
    result = [v for v in matches if parsed_range.satisfies(v)]
    result.sort(key=lambda v: (v.precedence_key(), v.build, str(v)))
    return tuple(result)


def max_satisfying(
    range_: RangeLike, candidates: Iterable[Union[str, Version]]
) -> Version | None:
    """Return the highest matching candidate, or ``None`` if none match."""
    matching = resolve(range_, candidates)
    return matching[-1] if matching else None
