"""Parse, compare and sort full SemVer 2.0.0 version strings (variant d28d-009).

Pure standard library. Versions follow https://semver.org/spec/v2.0.0.html:

    MAJOR.MINOR.PATCH[-PRERELEASE][+BUILD]

Validation is strict: no ``v`` prefix, no surrounding whitespace, no leading
zeros in numeric core or prerelease identifiers, no empty identifiers, and
only ASCII ``[0-9A-Za-z-]`` characters in identifiers. Non-string input raises
``TypeError``; malformed strings raise ``ValueError``.

Precedence ignores build metadata, as the spec requires. ``sort_semver``
breaks precedence ties by build metadata (plain string order, versions
without build metadata first) so the output never depends on input order.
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
_PRERELEASE_ID = r"(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_BUILD_ID = r"[0-9A-Za-z-]+"
_SEMVER_RE = re.compile(
    rf"(?P<major>{_NUMERIC})\.(?P<minor>{_NUMERIC})\.(?P<patch>{_NUMERIC})"
    rf"(?:-(?P<prerelease>{_PRERELEASE_ID}(?:\.{_PRERELEASE_ID})*))?"
    rf"(?:\+(?P<build>{_BUILD_ID}(?:\.{_BUILD_ID})*))?"
)

_PrereleaseKey = tuple[tuple[int, int, str], ...]
_PrecedenceKey = tuple[int, int, int, int, _PrereleaseKey]


@dataclass(frozen=True)
class SemVer:
    """A parsed SemVer 2.0.0 version.

    Equality is structural (build metadata included); use ``compare_semver``
    or ``precedence_key`` for spec precedence, which ignores build metadata.
    """

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text


def parse_semver(text: object) -> SemVer:
    """Parse a strict SemVer 2.0.0 string into a ``SemVer``."""
    if not isinstance(text, str):
        raise TypeError(f"version must be a str, got {type(text).__name__}")
    match = _SEMVER_RE.fullmatch(text)
    if match is None:
        raise ValueError(f"invalid semantic version: {text!r}")
    prerelease = match.group("prerelease")
    build = match.group("build")
    return SemVer(
        major=int(match.group("major")),
        minor=int(match.group("minor")),
        patch=int(match.group("patch")),
        prerelease=tuple(prerelease.split(".")) if prerelease else (),
        build=tuple(build.split(".")) if build else (),
    )


def _coerce(version: Union[SemVer, str]) -> SemVer:
    return version if isinstance(version, SemVer) else parse_semver(version)


def precedence_key(version: Union[SemVer, str]) -> _PrecedenceKey:
    """Return a tuple whose ordering matches SemVer 2.0.0 precedence.

    A release sorts after any of its prereleases; numeric prerelease
    identifiers compare numerically and sort before alphanumeric ones; a
    shorter identifier list sorts first when all shared identifiers are equal.
    """
    parsed = _coerce(version)
    identifiers = tuple(
        (0, int(ident), "") if ident.isdigit() else (1, 0, ident)
        for ident in parsed.prerelease
    )
    is_release = 0 if parsed.prerelease else 1
    return parsed.major, parsed.minor, parsed.patch, is_release, identifiers


def compare_semver(left: Union[SemVer, str], right: Union[SemVer, str]) -> int:
    """Return -1, 0 or 1 as ``left`` has lower, equal or higher precedence."""
    left_key = precedence_key(left)
    right_key = precedence_key(right)
    return (left_key > right_key) - (left_key < right_key)


def sort_semver(versions: Iterable[str], *, reverse: bool = False) -> list[str]:
    """Return the version strings sorted by precedence (ascending by default).

    Every entry is validated first; the first malformed entry raises with its
    index. Duplicates are kept. Ties in precedence are ordered by build
    metadata so the result is independent of input order.
    """
    if isinstance(versions, (str, bytes)):
        raise TypeError("versions must be an iterable of str, not a single string")
    parsed: list[tuple[SemVer, str]] = []
    for index, raw in enumerate(versions):
        try:
            parsed.append((parse_semver(raw), raw))
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"versions[{index}]: {exc}") from exc
    parsed.sort(
        key=lambda item: (precedence_key(item[0]), item[0].build),
        reverse=reverse,
    )
    return [raw for _, raw in parsed]
