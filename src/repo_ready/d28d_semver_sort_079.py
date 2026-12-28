"""Parse, compare and sort SemVer 2.0.0 version strings (variant d28d-079).

Pure standard library. Parsing is strict: the input must be exactly
``MAJOR.MINOR.PATCH[-PRERELEASE][+BUILD]`` as defined by https://semver.org/
with no ``v`` prefix, no surrounding whitespace and no leading zeros in
numeric components or numeric prerelease identifiers.

- ``parse_version`` turns a string into a frozen ``Version``.
- ``compare_versions`` implements SemVer precedence: build metadata is
  ignored, a prerelease ranks below its release, and prerelease identifiers
  compare numerically when all digits and lexically (ASCII) otherwise, with
  numeric identifiers ranking below alphanumeric ones.
- ``sort_versions`` orders by precedence and breaks precedence ties by build
  metadata, so the result never depends on the input order.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Union

__all__ = [
    "SemVerError",
    "Version",
    "compare_versions",
    "parse_version",
    "sort_versions",
]

_NUMERIC = r"0|[1-9][0-9]*"
_PRERELEASE_ID = r"(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_BUILD_ID = r"[0-9A-Za-z-]+"

_VERSION_RE = re.compile(
    rf"(?P<major>{_NUMERIC})\.(?P<minor>{_NUMERIC})\.(?P<patch>{_NUMERIC})"
    rf"(?:-(?P<prerelease>{_PRERELEASE_ID}(?:\.{_PRERELEASE_ID})*))?"
    rf"(?:\+(?P<build>{_BUILD_ID}(?:\.{_BUILD_ID})*))?"
)
_PRERELEASE_ID_RE = re.compile(_PRERELEASE_ID)
_BUILD_ID_RE = re.compile(_BUILD_ID)

VersionLike = Union["Version", str]


class SemVerError(ValueError):
    """Raised when a value is not a valid SemVer 2.0.0 version."""


def _identifier_key(identifier: str) -> tuple[int, int, str]:
    # The raw text breaks ties between build identifiers such as "01" and "1".
    if identifier.isdigit():
        return (0, int(identifier), identifier)
    return (1, 0, identifier)


@dataclass(frozen=True)
class Version:
    """A validated SemVer 2.0.0 version."""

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
                raise SemVerError(f"{name} must be non-negative, got {value}")
        _check_identifiers("prerelease", self.prerelease, _PRERELEASE_ID_RE)
        _check_identifiers("build", self.build, _BUILD_ID_RE)

    @property
    def is_prerelease(self) -> bool:
        return bool(self.prerelease)

    @property
    def precedence_key(self) -> tuple:
        """Key whose ordering matches SemVer precedence (build ignored)."""
        if self.prerelease:
            pre: tuple = (0, tuple(_identifier_key(i) for i in self.prerelease))
        else:
            pre = (1, ())
        return (self.major, self.minor, self.patch, pre)

    @property
    def sort_key(self) -> tuple:
        """Total-order key: precedence, then build metadata as a tie-breaker."""
        return (self.precedence_key, tuple(_identifier_key(i) for i in self.build))

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text


def _check_identifiers(
    field: str, identifiers: object, pattern: re.Pattern[str]
) -> None:
    if not isinstance(identifiers, tuple):
        raise TypeError(f"{field} must be a tuple of str")
    for identifier in identifiers:
        if not isinstance(identifier, str):
            raise TypeError(f"{field} identifiers must be str")
        if not pattern.fullmatch(identifier):
            raise SemVerError(f"invalid {field} identifier: {identifier!r}")


def parse_version(text: str) -> Version:
    """Parse a strict SemVer 2.0.0 string into a ``Version``."""
    if not isinstance(text, str):
        raise TypeError(f"version must be a str, got {type(text).__name__}")
    match = _VERSION_RE.fullmatch(text)
    if match is None:
        raise SemVerError(f"invalid semantic version: {text!r}")
    prerelease = match.group("prerelease")
    build = match.group("build")
    return Version(
        major=int(match.group("major")),
        minor=int(match.group("minor")),
        patch=int(match.group("patch")),
        prerelease=tuple(prerelease.split(".")) if prerelease else (),
        build=tuple(build.split(".")) if build else (),
    )


def _coerce(value: VersionLike) -> Version:
    if isinstance(value, Version):
        return value
    return parse_version(value)


def compare_versions(left: VersionLike, right: VersionLike) -> int:
    """Return -1, 0 or 1 by SemVer precedence; build metadata is ignored."""
    a = _coerce(left).precedence_key
    b = _coerce(right).precedence_key
    return (a > b) - (a < b)


def sort_versions(
    versions: Iterable[VersionLike], *, reverse: bool = False
) -> list[Version]:
    """Return parsed versions sorted by precedence, ties broken by build.

    Every item is validated before sorting; the first invalid item raises.
    """
    parsed = [_coerce(item) for item in versions]
    return sorted(parsed, key=lambda v: v.sort_key, reverse=reverse)
