"""Parse and sort versions by SemVer 2.0.0 precedence (https://semver.org).

Pure standard library.  :func:`parse_semver` accepts exactly
``MAJOR.MINOR.PATCH[-PRERELEASE][+BUILD]``: no ``v`` prefix, no surrounding
whitespace, ASCII only, and no leading zeros in the core numbers or in numeric
prerelease identifiers.

Precedence (rule 11 of the specification):

- major, minor and patch are compared numerically;
- a prerelease has lower precedence than the release with the same core;
- prerelease identifiers are compared left to right: numeric ones numerically,
  others in ASCII order, and numeric ones are lower than non-numeric ones;
- if all shared identifiers are equal, the shorter prerelease is lower;
- build metadata is ignored.

Versions that differ only in build metadata therefore have equal precedence.
So that sorted output does not depend on input order, :func:`sort_semvers`
breaks those ties by build identifiers in ASCII order, with no build metadata
first.  This tie-break is a convention of this module, not part of SemVer.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "InvalidSemVerError",
    "SemVer",
    "compare_precedence",
    "parse_semver",
    "precedence_key",
    "sort_semvers",
]

_NUMBER = r"(?:0|[1-9][0-9]*)"
# Either a number without leading zeros or anything containing a non-digit.
_PRERELEASE_ID = rf"(?:{_NUMBER}|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_BUILD_ID = r"[0-9A-Za-z-]+"
_SEMVER_RE = re.compile(
    rf"(?P<major>{_NUMBER})\.(?P<minor>{_NUMBER})\.(?P<patch>{_NUMBER})"
    rf"(?:-(?P<prerelease>{_PRERELEASE_ID}(?:\.{_PRERELEASE_ID})*))?"
    rf"(?:\+(?P<build>{_BUILD_ID}(?:\.{_BUILD_ID})*))?"
)


class InvalidSemVerError(ValueError):
    """Raised when a value is not a valid SemVer 2.0.0 version string."""


@dataclass(frozen=True)
class SemVer:
    """A parsed version; ``str()`` gives back the parsed text.

    Equality is structural, so it includes build metadata.  Use
    :func:`compare_precedence` to compare by SemVer precedence.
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


def parse_semver(text: str) -> SemVer:
    """Parse ``text``, raising :class:`InvalidSemVerError` if it is invalid."""
    match = _SEMVER_RE.fullmatch(text) if isinstance(text, str) else None
    if match is None:
        raise InvalidSemVerError(f"not a valid SemVer 2.0.0 version: {text!r}")
    prerelease = match["prerelease"]
    build = match["build"]
    return SemVer(
        major=int(match["major"]),
        minor=int(match["minor"]),
        patch=int(match["patch"]),
        prerelease=tuple(prerelease.split(".")) if prerelease else (),
        build=tuple(build.split(".")) if build else (),
    )


def _identifier_key(identifier: str) -> tuple[int, int, str]:
    if identifier.isdigit():
        # Without leading zeros, (length, text) orders numbers numerically.
        return (0, len(identifier), identifier)
    return (1, 0, identifier)


def precedence_key(version: SemVer) -> tuple:
    """Return a sort key for SemVer precedence, ignoring build metadata."""
    return (
        version.major,
        version.minor,
        version.patch,
        not version.prerelease,
        tuple(_identifier_key(part) for part in version.prerelease),
    )


def compare_precedence(left: str, right: str) -> int:
    """Return -1, 0 or 1 as ``left`` is lower than, equal to or above ``right``."""
    left_key = precedence_key(parse_semver(left))
    right_key = precedence_key(parse_semver(right))
    return (left_key > right_key) - (left_key < right_key)


def _sort_key(text: str) -> tuple:
    version = parse_semver(text)
    return precedence_key(version), version.build


def sort_semvers(versions: Iterable[str], *, reverse: bool = False) -> list[str]:
    """Return ``versions`` sorted from lowest to highest precedence.

    Duplicates are kept.  ``reverse=True`` gives the exact reverse order,
    build metadata tie-breaks included.  Raises :class:`InvalidSemVerError`
    for the first invalid entry.
    """
    return sorted(versions, key=_sort_key, reverse=reverse)
