"""Parse SemVer 2.0 strings and sort them by precedence.

:func:`parse_semver` turns a string such as ``1.2.3-rc.1+build.5`` into a
:class:`SemVer`.  Parsing is strict: no leading ``v``, no surrounding
whitespace, no leading zeros in numeric core or prerelease identifiers, and
only ASCII alphanumerics and hyphens in identifiers.

Precedence follows SemVer 2.0 section 11: core numbers compare numerically, a
prerelease version ranks below its release, prerelease identifiers compare
left to right (numeric identifiers numerically and below alphanumeric ones,
alphanumeric identifiers by ASCII order, and a longer list wins when all
shared identifiers are equal).  Build metadata never affects precedence.

:func:`sort_versions` is deterministic regardless of input order: versions of
equal precedence (differing only in build metadata) are ordered by their
text.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

_NUMERIC = r"0|[1-9][0-9]*"
_PRERELEASE_ID = r"(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_BUILD_ID = r"[0-9A-Za-z-]+"
_SEMVER_RE = re.compile(
    rf"(?P<major>{_NUMERIC})\.(?P<minor>{_NUMERIC})\.(?P<patch>{_NUMERIC})"
    rf"(?:-(?P<prerelease>{_PRERELEASE_ID}(?:\.{_PRERELEASE_ID})*))?"
    rf"(?:\+(?P<build>{_BUILD_ID}(?:\.{_BUILD_ID})*))?"
)

PrecedenceKey = tuple[int, int, int, tuple[object, ...]]


class SemVerError(ValueError):
    """Raised when a string is not a valid SemVer 2.0 version."""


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

    @property
    def is_prerelease(self) -> bool:
        return bool(self.prerelease)


def parse_semver(text: str) -> SemVer:
    """Parse ``text`` as a SemVer 2.0 version or raise :class:`SemVerError`."""
    if not isinstance(text, str):
        raise TypeError(f"version must be a string, got {type(text).__name__}")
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


def _identifier_key(identifier: str) -> tuple[int, int, str]:
    if identifier.isdigit():
        return (0, int(identifier), "")
    return (1, 0, identifier)


def precedence_key(version: SemVer) -> PrecedenceKey:
    """Return a key whose ordering matches SemVer 2.0 precedence."""
    if version.prerelease:
        prerelease_key: tuple[object, ...] = (
            0,
            tuple(_identifier_key(part) for part in version.prerelease),
        )
    else:
        prerelease_key = (1,)
    return (version.major, version.minor, version.patch, prerelease_key)


def compare_versions(left: str, right: str) -> int:
    """Return -1, 0 or 1 as ``left`` has lower, equal or higher precedence."""
    left_key = precedence_key(parse_semver(left))
    right_key = precedence_key(parse_semver(right))
    return (left_key > right_key) - (left_key < right_key)


def sort_versions(versions: Iterable[str], *, reverse: bool = False) -> list[str]:
    """Return ``versions`` sorted by precedence, lowest first unless ``reverse``.

    Every entry is validated first; the first invalid one raises
    :class:`SemVerError`.  Ties in precedence are broken by the version text
    so the result does not depend on input order.
    """
    if isinstance(versions, str):
        raise TypeError("versions must be an iterable of strings, not a string")
    parsed = [(parse_semver(text), text) for text in versions]
    parsed.sort(key=lambda item: (precedence_key(item[0]), item[1]), reverse=reverse)
    return [text for _, text in parsed]
