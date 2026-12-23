"""Parse SemVer 2.0 versions and sort them by precedence.

Pure standard library. ``parse_semver`` turns a strict ``MAJOR.MINOR.PATCH``
string with optional ``-prerelease`` and ``+build`` parts into a
:class:`SemVer`. ``compare_semver`` and ``sort_semvers`` apply the SemVer 2.0
precedence rules (spec item 11):

- MAJOR, MINOR and PATCH compare numerically.
- A version with a prerelease has lower precedence than the same version
  without one.
- Prerelease identifiers compare left to right: numeric identifiers
  numerically, alphanumeric ones in ASCII order, numeric below alphanumeric,
  and a shorter identifier list is lower when all preceding ones are equal.
- Build metadata is ignored for precedence.

Versions of equal precedence (differing only in build metadata) are ordered
by their original text so ``sort_semvers`` output never depends on input order.
Invalid input raises ``TypeError`` (non-strings) or ``ValueError`` (malformed).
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
    "sort_semvers",
]

_NUMERIC = r"0|[1-9][0-9]*"
_PRERELEASE_ID = r"(?:0|[1-9][0-9]*|[0-9]*[a-zA-Z-][0-9a-zA-Z-]*)"
_BUILD_ID = r"[0-9a-zA-Z-]+"
_SEMVER_RE = re.compile(
    rf"(?P<major>{_NUMERIC})\.(?P<minor>{_NUMERIC})\.(?P<patch>{_NUMERIC})"
    rf"(?:-(?P<prerelease>{_PRERELEASE_ID}(?:\.{_PRERELEASE_ID})*))?"
    rf"(?:\+(?P<build>{_BUILD_ID}(?:\.{_BUILD_ID})*))?"
)

_PrereleaseKey = tuple[tuple[int, int, str], ...]
PrecedenceKey = tuple[int, int, int, int, _PrereleaseKey]


@dataclass(frozen=True)
class SemVer:
    """A parsed semantic version."""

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


def parse_semver(text: str) -> SemVer:
    """Parse a strict SemVer 2.0 string.

    Raises ``TypeError`` for non-string input and ``ValueError`` when the text
    is not a valid semantic version (leading zeros in numeric parts, empty
    identifiers, invalid characters, surrounding whitespace, ``v`` prefix...).
    """
    if not isinstance(text, str):
        raise TypeError(f"version must be a string, got {type(text).__name__}")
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


def _coerce(version: Union[str, SemVer]) -> SemVer:
    if isinstance(version, SemVer):
        return version
    return parse_semver(version)


def precedence_key(version: Union[str, SemVer]) -> PrecedenceKey:
    """Return a sort key that orders versions by SemVer 2.0 precedence."""
    parsed = _coerce(version)
    # A release (no prerelease) outranks any prerelease of the same version.
    is_release = 0 if parsed.prerelease else 1
    identifiers = tuple(
        (0, int(ident), "") if ident.isdigit() else (1, 0, ident)
        for ident in parsed.prerelease
    )
    return parsed.major, parsed.minor, parsed.patch, is_release, identifiers


def compare_semver(left: Union[str, SemVer], right: Union[str, SemVer]) -> int:
    """Return -1, 0 or 1 comparing precedence; build metadata is ignored."""
    left_key = precedence_key(left)
    right_key = precedence_key(right)
    return (left_key > right_key) - (left_key < right_key)


def sort_semvers(versions: Iterable[str], *, reverse: bool = False) -> list[str]:
    """Sort version strings by precedence, ascending unless ``reverse``.

    Every entry is validated first; the first invalid one raises. Ties in
    precedence are broken by the original text, so the result is the same for
    any permutation of the input. Duplicates are preserved.
    """
    if isinstance(versions, (str, bytes)):
        raise TypeError("versions must be an iterable of strings, not a single string")
    keyed = [(precedence_key(parse_semver(text)), text) for text in versions]
    keyed.sort(reverse=reverse)
    return [text for _, text in keyed]
