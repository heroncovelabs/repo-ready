"""Parse, compare and sort full SemVer 2.0.0 version strings (variant d28d-099).

Pure standard library. Versions follow https://semver.org/spec/v2.0.0.html:

    MAJOR.MINOR.PATCH[-PRERELEASE][+BUILD]

- ``parse_semver`` strictly parses one string into a frozen ``SemVer``. No
  ``v`` prefix, surrounding whitespace, leading zeros in numeric parts, empty
  identifiers or characters outside ``[0-9A-Za-z-]`` are accepted.
- ``compare_semver`` returns -1, 0 or 1 by SemVer *precedence*, so build
  metadata is ignored (``1.0.0+a`` and ``1.0.0+b`` compare equal).
- ``SemVer`` ordering and ``sort_semver`` use precedence first and then build
  metadata as a tie-breaker, giving a total, input-order independent result.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Union

__all__ = ["SemVer", "compare_semver", "parse_semver", "sort_semver"]

_NUMERIC = r"0|[1-9][0-9]*"
_PRERELEASE_ID = r"(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_BUILD_ID = r"[0-9A-Za-z-]+"
_SEMVER_RE = re.compile(
    rf"({_NUMERIC})\.({_NUMERIC})\.({_NUMERIC})"
    rf"(?:-({_PRERELEASE_ID}(?:\.{_PRERELEASE_ID})*))?"
    rf"(?:\+({_BUILD_ID}(?:\.{_BUILD_ID})*))?"
)
_PRERELEASE_ID_RE = re.compile(_PRERELEASE_ID)
_BUILD_ID_RE = re.compile(_BUILD_ID)
_DIGITS_RE = re.compile(r"[0-9]+")

_IdentifierKey = tuple[int, Union[int, str]]
_PrecedenceKey = tuple[int, int, int, tuple[int, tuple[_IdentifierKey, ...]]]


def _identifier_key(identifier: str) -> _IdentifierKey:
    # Numeric identifiers sort numerically and always before alphanumeric ones.
    if _DIGITS_RE.fullmatch(identifier):
        return (0, int(identifier))
    return (1, identifier)


@dataclass(frozen=True, order=False)
class SemVer:
    """A validated SemVer 2.0.0 version; ``str()`` gives its canonical text."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("major", "minor", "patch"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{name} must be an int, got {type(value).__name__}")
            if value < 0:
                raise ValueError(f"{name} must be non-negative, got {value}")
        _check_identifiers("prerelease", self.prerelease, _PRERELEASE_ID_RE)
        _check_identifiers("build", self.build, _BUILD_ID_RE)

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text

    @property
    def is_prerelease(self) -> bool:
        return bool(self.prerelease)

    def precedence_key(self) -> _PrecedenceKey:
        """Key ordering versions by SemVer precedence (build metadata ignored)."""
        if self.prerelease:
            pre = (0, tuple(_identifier_key(i) for i in self.prerelease))
        else:
            # A normal release has higher precedence than any of its prereleases.
            pre = (1, ())
        return (self.major, self.minor, self.patch, pre)

    def sort_key(self) -> tuple[_PrecedenceKey, tuple[str, ...]]:
        """Total-order key: precedence, then build metadata as a tie-breaker."""
        return (self.precedence_key(), self.build)

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, SemVer):
            return NotImplemented
        return self.sort_key() < other.sort_key()

    def __le__(self, other: object) -> bool:
        if not isinstance(other, SemVer):
            return NotImplemented
        return self.sort_key() <= other.sort_key()

    def __gt__(self, other: object) -> bool:
        if not isinstance(other, SemVer):
            return NotImplemented
        return self.sort_key() > other.sort_key()

    def __ge__(self, other: object) -> bool:
        if not isinstance(other, SemVer):
            return NotImplemented
        return self.sort_key() >= other.sort_key()


def _check_identifiers(field: str, identifiers: object, pattern: re.Pattern[str]) -> None:
    if not isinstance(identifiers, tuple):
        raise TypeError(f"{field} must be a tuple of str, got {type(identifiers).__name__}")
    for identifier in identifiers:
        if not isinstance(identifier, str):
            raise TypeError(f"{field} identifiers must be str, got {type(identifier).__name__}")
        if not pattern.fullmatch(identifier):
            raise ValueError(f"invalid {field} identifier: {identifier!r}")


def parse_semver(text: str) -> SemVer:
    """Strictly parse a SemVer 2.0.0 string.

    Raises ``TypeError`` for non-string input and ``ValueError`` for any string
    that is not a valid SemVer 2.0.0 version.
    """
    if not isinstance(text, str):
        raise TypeError(f"version must be a str, got {type(text).__name__}")
    match = _SEMVER_RE.fullmatch(text)
    if match is None:
        raise ValueError(f"invalid semantic version: {text!r}")
    major, minor, patch, prerelease, build = match.groups()
    return SemVer(
        major=int(major),
        minor=int(minor),
        patch=int(patch),
        prerelease=tuple(prerelease.split(".")) if prerelease else (),
        build=tuple(build.split(".")) if build else (),
    )


def _coerce(version: SemVer | str) -> SemVer:
    return version if isinstance(version, SemVer) else parse_semver(version)


def compare_semver(left: SemVer | str, right: SemVer | str) -> int:
    """Return -1, 0 or 1 comparing two versions by SemVer precedence."""
    left_key = _coerce(left).precedence_key()
    right_key = _coerce(right).precedence_key()
    return (left_key > right_key) - (left_key < right_key)


def sort_semver(versions: Iterable[str], *, reverse: bool = False) -> list[str]:
    """Return version strings sorted ascending (or descending with ``reverse``).

    Every item is validated first, so one malformed entry raises before any
    result is produced. Duplicates are kept; the output never depends on input
    order because ties are broken by build metadata and the strict grammar
    makes equal versions textually identical.
    """
    parsed = [parse_semver(version) for version in versions]
    return [str(version) for version in sorted(parsed, reverse=reverse)]
