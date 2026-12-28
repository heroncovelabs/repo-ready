"""Parse, compare and sort SemVer 2.0.0 version strings.

Pure standard library. The public API is:

- ``SemVer``: frozen dataclass holding ``major``, ``minor``, ``patch`` (ints),
  ``prerelease`` and ``build`` (tuples of identifier strings). Direct
  construction is validated the same way as parsing.
- ``parse_semver(text)``: strict parse of a full SemVer 2.0.0 string.
  Raises ``TypeError`` for non-strings and ``ValueError`` for malformed text.
- ``compare_semver(left, right)``: returns -1, 0 or 1 by SemVer precedence.
  Build metadata is ignored for precedence.
- ``sort_semver(versions)``: returns a new list of ``SemVer`` sorted ascending
  by precedence. Versions with equal precedence are ordered by their canonical
  text so the output is fully deterministic.

Precedence rules follow the specification: numeric core compared as integers;
a version with a prerelease sorts before the same core without one; prerelease
identifiers compare numerically when both are numeric, numeric identifiers sort
before alphanumeric ones, alphanumeric identifiers compare in ASCII order, and a
longer list with an equal prefix sorts later.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Union

__all__ = ["SemVer", "parse_semver", "compare_semver", "sort_semver"]

_NUMERIC = r"0|[1-9][0-9]*"
_PRE_IDENT = r"0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*"
_BUILD_IDENT = r"[0-9A-Za-z-]+"

_SEMVER_RE = re.compile(
    rf"({_NUMERIC})\.({_NUMERIC})\.({_NUMERIC})"
    rf"(?:-((?:{_PRE_IDENT})(?:\.(?:{_PRE_IDENT}))*))?"
    rf"(?:\+((?:{_BUILD_IDENT})(?:\.(?:{_BUILD_IDENT}))*))?"
)
_PRE_IDENT_RE = re.compile(rf"(?:{_PRE_IDENT})")
_BUILD_IDENT_RE = re.compile(rf"(?:{_BUILD_IDENT})")

PrecedenceKey = tuple


def _check_number(name: str, value: object) -> None:
    if type(value) is not int:
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")


def _check_identifiers(
    name: str, values: object, pattern: "re.Pattern[str]"
) -> None:
    if not isinstance(values, tuple):
        raise TypeError(f"{name} must be a tuple of str, got {type(values).__name__}")
    for ident in values:
        if not isinstance(ident, str):
            raise TypeError(f"{name} entries must be str, got {type(ident).__name__}")
        if pattern.fullmatch(ident) is None:
            raise ValueError(f"invalid {name} identifier: {ident!r}")


def _identifier_key(ident: str) -> tuple[int, int, str]:
    # Numeric identifiers sort before alphanumeric ones.
    if ident.isdigit():
        return (0, int(ident), "")
    return (1, 0, ident)


@dataclass(frozen=True)
class SemVer:
    """A validated SemVer 2.0.0 version."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _check_number("major", self.major)
        _check_number("minor", self.minor)
        _check_number("patch", self.patch)
        _check_identifiers("prerelease", self.prerelease, _PRE_IDENT_RE)
        _check_identifiers("build", self.build, _BUILD_IDENT_RE)

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text

    def precedence_key(self) -> PrecedenceKey:
        """Return a tuple that orders versions by SemVer precedence."""
        core = (self.major, self.minor, self.patch)
        if not self.prerelease:
            return core + (1, ())
        return core + (0, tuple(_identifier_key(i) for i in self.prerelease))


def parse_semver(text: str) -> SemVer:
    """Parse a full SemVer 2.0.0 string.

    Raises ``TypeError`` if ``text`` is not a ``str`` and ``ValueError`` if it
    is not a valid SemVer 2.0.0 version (including empty strings and any
    surrounding whitespace).
    """
    if not isinstance(text, str):
        raise TypeError(f"version must be a str, got {type(text).__name__}")
    match = _SEMVER_RE.fullmatch(text)
    if match is None:
        raise ValueError(f"not a valid SemVer 2.0.0 version: {text!r}")
    major, minor, patch, pre, build = match.groups()
    return SemVer(
        major=int(major),
        minor=int(minor),
        patch=int(patch),
        prerelease=tuple(pre.split(".")) if pre else (),
        build=tuple(build.split(".")) if build else (),
    )


def _coerce(version: Union[str, SemVer]) -> SemVer:
    if isinstance(version, SemVer):
        return version
    return parse_semver(version)


def compare_semver(left: Union[str, SemVer], right: Union[str, SemVer]) -> int:
    """Return -1, 0 or 1 comparing ``left`` to ``right`` by SemVer precedence."""
    left_key = _coerce(left).precedence_key()
    right_key = _coerce(right).precedence_key()
    if left_key < right_key:
        return -1
    if left_key > right_key:
        return 1
    return 0


def sort_semver(versions: Iterable[Union[str, SemVer]]) -> list[SemVer]:
    """Return the versions sorted ascending by precedence.

    Ties (equal precedence, differing only in build metadata) are ordered by
    canonical text. A bare string is rejected rather than iterated character
    by character.
    """
    if isinstance(versions, str):
        raise TypeError("sort_semver expects an iterable of versions, not a str")
    parsed = [_coerce(v) for v in versions]
    return sorted(parsed, key=lambda v: (v.precedence_key(), str(v)))
