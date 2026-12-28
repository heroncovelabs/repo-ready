"""Parse, compare and sort full SemVer 2.0.0 version strings (variant d28d-169).

Pure standard library. Parsing is strict and follows https://semver.org/:

- ``MAJOR.MINOR.PATCH`` are non-negative integers without leading zeros.
- An optional prerelease follows ``-`` as dot-separated identifiers of
  ``[0-9A-Za-z-]``; numeric identifiers must not have leading zeros.
- Optional build metadata follows ``+`` as dot-separated identifiers of
  ``[0-9A-Za-z-]`` (leading zeros allowed).
- No ``v`` prefix, surrounding whitespace or empty identifiers are accepted.

Precedence ignores build metadata, as the spec requires. ``sort_semver``
breaks precedence ties by the version string itself so that the output does
not depend on the input order.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Union

__all__ = [
    "SemVer",
    "compare_semver",
    "parse_semver",
    "precedence_key",
    "sort_semver",
]

_NUMERIC = r"0|[1-9][0-9]*"
_PRERELEASE_IDENT = r"(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_BUILD_IDENT = r"[0-9A-Za-z-]+"
_SEMVER_RE = re.compile(
    rf"({_NUMERIC})\.({_NUMERIC})\.({_NUMERIC})"
    rf"(?:-({_PRERELEASE_IDENT}(?:\.{_PRERELEASE_IDENT})*))?"
    rf"(?:\+({_BUILD_IDENT}(?:\.{_BUILD_IDENT})*))?"
)

# A prerelease identifier key: numeric identifiers sort before alphanumeric
# ones, numerics compare by value and alphanumerics compare in ASCII order.
_IdentKey = tuple[int, int, str]
_PrecedenceKey = tuple[int, int, int, int, tuple[_IdentKey, ...]]


def _check_idents(name: str, idents: tuple[str, ...], pattern: str) -> None:
    if not isinstance(idents, tuple):
        raise TypeError(f"{name} must be a tuple, got {type(idents).__name__}")
    for ident in idents:
        if not isinstance(ident, str) or re.fullmatch(pattern, ident) is None:
            raise ValueError(f"invalid {name} identifier: {ident!r}")


@dataclass(frozen=True)
class SemVer:
    """A parsed SemVer 2.0.0 version."""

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
        _check_idents("prerelease", self.prerelease, _PRERELEASE_IDENT)
        _check_idents("build", self.build, _BUILD_IDENT)

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text


VersionLike = Union[SemVer, str]


def parse_semver(text: str) -> SemVer:
    """Parse ``text`` as a strict SemVer 2.0.0 string.

    Raises ``TypeError`` for non-strings and ``ValueError`` for malformed input.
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


def _coerce(version: VersionLike) -> SemVer:
    if isinstance(version, SemVer):
        return version
    return parse_semver(version)


def _ident_key(identifier: str) -> _IdentKey:
    if identifier.isdigit():
        return (0, int(identifier), "")
    return (1, 0, identifier)


def precedence_key(version: VersionLike) -> _PrecedenceKey:
    """Return a key whose ordering matches SemVer precedence.

    A release sorts after any of its prereleases; build metadata is ignored.
    """
    v = _coerce(version)
    is_release = 0 if v.prerelease else 1
    idents = tuple(_ident_key(ident) for ident in v.prerelease)
    return (v.major, v.minor, v.patch, is_release, idents)


def compare_semver(left: VersionLike, right: VersionLike) -> int:
    """Return -1, 0 or 1 as ``left`` has lower, equal or higher precedence."""
    left_key = precedence_key(left)
    right_key = precedence_key(right)
    return (left_key > right_key) - (left_key < right_key)


def sort_semver(versions: Iterable[VersionLike], *, reverse: bool = False) -> list[SemVer]:
    """Return ``versions`` parsed and sorted by precedence.

    Versions of equal precedence (differing only in build metadata) are ordered
    by their string form, so the result is independent of input order. Raises
    ``TypeError``/``ValueError`` naming the index of the first bad record.
    """
    parsed: list[SemVer] = []
    for index, version in enumerate(versions):
        try:
            parsed.append(_coerce(version))
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"record {index}: {exc}") from exc
    return sorted(parsed, key=lambda v: (precedence_key(v), str(v)), reverse=reverse)
