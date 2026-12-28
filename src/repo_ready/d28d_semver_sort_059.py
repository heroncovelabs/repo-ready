"""Parse, compare and sort Semantic Versioning 2.0.0 strings (variant d28d-059).

Pure standard library.  Parsing is strict: the whole string must be a SemVer
2.0.0 version, with no ``v`` prefix, surrounding whitespace, non-ASCII digits or
leading zeros in numeric components.  Anything else raises :class:`SemVerError`.

:func:`compare_semver` follows SemVer precedence, so build metadata is ignored.
:func:`sort_semver` follows the same precedence and breaks ties on build
metadata (none first, then identifier by identifier in ASCII order), so its
output does not depend on the input order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = ["SemVer", "SemVerError", "compare_semver", "parse_semver", "sort_semver"]

_NUMBER = r"(?:0|[1-9][0-9]*)"
# A numeric identifier without leading zeros, or one holding a non-digit.
_PRERELEASE_ID = rf"(?:{_NUMBER}|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_BUILD_ID = r"[0-9A-Za-z-]+"
_PRERELEASE_RE = re.compile(_PRERELEASE_ID)
_BUILD_RE = re.compile(_BUILD_ID)
_SEMVER_RE = re.compile(
    rf"({_NUMBER})\.({_NUMBER})\.({_NUMBER})"
    rf"(?:-({_PRERELEASE_ID}(?:\.{_PRERELEASE_ID})*))?"
    rf"(?:\+({_BUILD_ID}(?:\.{_BUILD_ID})*))?"
)


class SemVerError(ValueError):
    """Raised for anything that is not a valid SemVer 2.0.0 version."""


@dataclass(frozen=True)
class SemVer:
    """A validated version; ``str()`` gives back its canonical string.

    Equality covers every field, build metadata included.  Use
    :func:`compare_semver` for precedence.
    """

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for field in ("major", "minor", "patch"):
            value = getattr(self, field)
            if type(value) is not int or value < 0:
                raise SemVerError(f"{field} must be a non-negative int")
            try:
                str(value)
            except ValueError:  # beyond the interpreter's int-to-str limit
                raise SemVerError(f"{field} has too many digits") from None
        for field, pattern in (("prerelease", _PRERELEASE_RE), ("build", _BUILD_RE)):
            identifiers = getattr(self, field)
            if not isinstance(identifiers, tuple):
                raise SemVerError(f"{field} must be a tuple of identifiers")
            for identifier in identifiers:
                if not isinstance(identifier, str) or not pattern.fullmatch(identifier):
                    raise SemVerError(f"invalid {field} identifier: {identifier!r}")

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text


def parse_semver(text: str) -> SemVer:
    """Parse ``text`` into a :class:`SemVer`, raising :class:`SemVerError`."""
    if not isinstance(text, str):
        raise SemVerError(f"version must be a string, got {type(text).__name__}")
    match = _SEMVER_RE.fullmatch(text)
    if match is None:
        raise SemVerError(f"invalid SemVer 2.0.0 version: {text!r}")
    major, minor, patch, prerelease, build = match.groups()
    try:
        core = int(major), int(minor), int(patch)
    except ValueError:  # beyond the interpreter's str-to-int limit
        raise SemVerError("version number has too many digits") from None
    return SemVer(
        *core,
        prerelease=tuple(prerelease.split(".")) if prerelease else (),
        build=tuple(build.split(".")) if build else (),
    )


def _coerce(version: str | SemVer) -> SemVer:
    return version if isinstance(version, SemVer) else parse_semver(version)


def _identifier_key(identifier: str) -> tuple[int, int, str]:
    # Numeric identifiers rank below alphanumeric ones.  Without leading zeros,
    # (length, text) orders them numerically at any size.
    if identifier.isdigit():
        return 0, len(identifier), identifier
    return 1, 0, identifier


def _precedence_key(version: SemVer) -> tuple:
    return (
        version.major,
        version.minor,
        version.patch,
        not version.prerelease,  # a release ranks above its prereleases
        tuple(_identifier_key(i) for i in version.prerelease),
    )


def compare_semver(left: str | SemVer, right: str | SemVer) -> int:
    """Return -1, 0 or 1 as ``left`` has lower, equal or higher precedence."""
    a = _precedence_key(_coerce(left))
    b = _precedence_key(_coerce(right))
    return (a > b) - (a < b)


def sort_semver(
    versions: Iterable[str | SemVer], *, reverse: bool = False
) -> list[SemVer]:
    """Return ``versions`` parsed and sorted, lowest first unless ``reverse``.

    Duplicates are kept.  One invalid entry raises :class:`SemVerError`, as does
    passing a single string instead of a collection of versions.
    """
    if isinstance(versions, (str, bytes)) or not isinstance(versions, Iterable):
        raise SemVerError("versions must be an iterable of versions")
    if not isinstance(reverse, bool):
        raise SemVerError("reverse must be a bool")
    return sorted(
        (_coerce(v) for v in versions),
        key=lambda v: (_precedence_key(v), v.build),
        reverse=reverse,
    )
