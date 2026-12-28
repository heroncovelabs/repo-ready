"""Parse, compare and sort full SemVer 2.0.0 versions (variant d28d-139).

Pure standard library. Versions follow https://semver.org/spec/v2.0.0.html
exactly: ``MAJOR.MINOR.PATCH[-PRERELEASE][+BUILD]`` with no ``v`` prefix, no
surrounding whitespace and no leading zeros in numeric components.

Precedence rules:

- ``MAJOR``, ``MINOR`` and ``PATCH`` compare numerically.
- A version with a prerelease ranks below the same version without one.
- Prerelease identifiers compare left to right: numeric identifiers compare
  numerically, alphanumeric identifiers compare by ASCII order, numeric ranks
  below alphanumeric, and a shorter list ranks below a longer one that it
  prefixes.
- Build metadata is ignored for precedence.

``sort_semver`` breaks precedence ties (versions differing only in build
metadata) by their canonical string so the output never depends on input order.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "SemVer",
    "SemVerError",
    "compare_semver",
    "is_valid_semver",
    "parse_semver",
    "sort_semver",
]

_NUMERIC = r"0|[1-9][0-9]*"
_PRERELEASE_ID = r"(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_BUILD_ID = r"[0-9A-Za-z-]+"

_SEMVER_RE = re.compile(
    rf"(?P<major>{_NUMERIC})\.(?P<minor>{_NUMERIC})\.(?P<patch>{_NUMERIC})"
    rf"(?:-(?P<prerelease>{_PRERELEASE_ID}(?:\.{_PRERELEASE_ID})*))?"
    rf"(?:\+(?P<build>{_BUILD_ID}(?:\.{_BUILD_ID})*))?"
)
_PRERELEASE_ID_RE = re.compile(_PRERELEASE_ID)
_BUILD_ID_RE = re.compile(_BUILD_ID)

_PrereleaseKey = tuple[tuple[int, int, str], ...]
PrecedenceKey = tuple[int, int, int, int, _PrereleaseKey]


class SemVerError(ValueError):
    """Raised when a value is not a valid SemVer 2.0.0 version."""


@dataclass(frozen=True)
class SemVer:
    """A validated SemVer 2.0.0 version.

    Equality is structural (build metadata included); use ``compare_semver``
    or ``precedence_key`` for SemVer precedence.
    """

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("major", "minor", "patch"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an int, got {type(value).__name__}")
            if value < 0:
                raise SemVerError(f"{name} must be non-negative, got {value}")
        _check_identifiers("prerelease", self.prerelease, _PRERELEASE_ID_RE)
        _check_identifiers("build", self.build, _BUILD_ID_RE)

    @property
    def is_prerelease(self) -> bool:
        return bool(self.prerelease)

    def precedence_key(self) -> PrecedenceKey:
        """Return a tuple whose natural ordering matches SemVer precedence."""
        prerelease_key = tuple(
            (0, int(ident), "") if ident.isdigit() else (1, 0, ident)
            for ident in self.prerelease
        )
        is_release = 0 if self.prerelease else 1
        return (self.major, self.minor, self.patch, is_release, prerelease_key)

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text


def _check_identifiers(
    field: str, identifiers: tuple[str, ...], pattern: re.Pattern[str]
) -> None:
    if not isinstance(identifiers, tuple):
        raise TypeError(f"{field} must be a tuple of str, got {type(identifiers).__name__}")
    for ident in identifiers:
        if not isinstance(ident, str):
            raise TypeError(f"{field} identifiers must be str, got {type(ident).__name__}")
        if pattern.fullmatch(ident) is None:
            raise SemVerError(f"invalid {field} identifier: {ident!r}")


def parse_semver(text: str) -> SemVer:
    """Parse ``text`` as a strict SemVer 2.0.0 version.

    Raises ``TypeError`` for non-strings and ``SemVerError`` for malformed text.
    """
    if not isinstance(text, str):
        raise TypeError(f"version must be a str, got {type(text).__name__}")
    match = _SEMVER_RE.fullmatch(text)
    if match is None:
        raise SemVerError(f"invalid semantic version: {text!r}")
    prerelease = match.group("prerelease")
    build = match.group("build")
    return SemVer(
        major=int(match.group("major")),
        minor=int(match.group("minor")),
        patch=int(match.group("patch")),
        prerelease=tuple(prerelease.split(".")) if prerelease else (),
        build=tuple(build.split(".")) if build else (),
    )


def is_valid_semver(text: object) -> bool:
    """Return True when ``text`` is a string holding a valid SemVer 2.0.0 version."""
    return isinstance(text, str) and _SEMVER_RE.fullmatch(text) is not None


def _coerce(value: str | SemVer) -> SemVer:
    return value if isinstance(value, SemVer) else parse_semver(value)


def compare_semver(left: str | SemVer, right: str | SemVer) -> int:
    """Return -1, 0 or 1 as ``left`` has lower, equal or higher precedence."""
    left_key = _coerce(left).precedence_key()
    right_key = _coerce(right).precedence_key()
    return (left_key > right_key) - (left_key < right_key)


def sort_semver(
    versions: Iterable[str | SemVer], *, reverse: bool = False
) -> list[SemVer]:
    """Return ``versions`` parsed and sorted by SemVer precedence.

    Ties in precedence are broken by canonical string, so the result is fully
    deterministic. Any malformed entry raises ``SemVerError`` (or
    ``TypeError``) naming its index; nothing is silently dropped.
    """
    if isinstance(versions, (str, bytes)):
        raise TypeError("versions must be an iterable of versions, not a single string")
    parsed: list[SemVer] = []
    for index, value in enumerate(versions):
        try:
            parsed.append(_coerce(value))
        except SemVerError as exc:
            raise SemVerError(f"versions[{index}]: {exc}") from exc
        except TypeError as exc:
            raise TypeError(f"versions[{index}]: {exc}") from exc
    return sorted(
        parsed, key=lambda version: (version.precedence_key(), str(version)), reverse=reverse
    )
