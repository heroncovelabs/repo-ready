"""Parse, compare and sort full SemVer 2.0.0 version strings (variant d28d-149).

Pure standard library. ``parse_semver`` accepts ``MAJOR.MINOR.PATCH`` with
optional ``-prerelease`` and ``+build`` suffixes exactly as defined by
https://semver.org/spec/v2.0.0.html and rejects anything else (leading
``v``, surrounding whitespace, leading zeros in numeric identifiers, empty
identifiers, non-ASCII characters, non-string input).

``compare_semver`` implements SemVer precedence: build metadata is ignored,
so two versions that differ only in build metadata compare equal.
``sort_semver`` orders by precedence and then breaks ties on build metadata
so the result never depends on input order.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "SemVer",
    "SemVerError",
    "compare_semver",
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


class SemVerError(ValueError):
    """Raised when a value is not a valid SemVer 2.0.0 version."""


@dataclass(frozen=True)
class SemVer:
    """A parsed SemVer 2.0.0 version.

    Numeric prerelease identifiers are stored as ``int``, alphanumeric ones as
    ``str``. Build identifiers are always ``str``.
    """

    major: int
    minor: int
    patch: int
    prerelease: tuple[int | str, ...] = ()
    build: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("major", "minor", "patch"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise SemVerError(f"{name} must be a non-negative int, got {value!r}")
        if not isinstance(self.prerelease, tuple):
            raise SemVerError(f"prerelease must be a tuple, got {self.prerelease!r}")
        for ident in self.prerelease:
            if type(ident) is int:
                if ident < 0:
                    raise SemVerError(f"invalid prerelease identifier {ident!r}")
            elif not (
                isinstance(ident, str)
                and _PRERELEASE_ID_RE.fullmatch(ident)
                and not ident.isdigit()
            ):
                raise SemVerError(f"invalid prerelease identifier {ident!r}")
        if not isinstance(self.build, tuple):
            raise SemVerError(f"build must be a tuple, got {self.build!r}")
        for ident in self.build:
            if not (isinstance(ident, str) and _BUILD_ID_RE.fullmatch(ident)):
                raise SemVerError(f"invalid build identifier {ident!r}")

    @property
    def is_prerelease(self) -> bool:
        return bool(self.prerelease)

    def precedence_key(self) -> tuple[object, ...]:
        """Return a key whose ordering matches SemVer precedence.

        A release sorts after all of its prereleases; within a prerelease,
        numeric identifiers sort before alphanumeric ones and a shorter
        identifier list sorts before a longer one sharing the same prefix.
        """
        if not self.prerelease:
            return (self.major, self.minor, self.patch, 1, ())
        idents = tuple(
            (0, ident, "") if isinstance(ident, int) else (1, 0, ident)
            for ident in self.prerelease
        )
        return (self.major, self.minor, self.patch, 0, idents)

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(str(ident) for ident in self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text


def parse_semver(text: str) -> SemVer:
    """Parse a strict SemVer 2.0.0 string, raising ``SemVerError`` if invalid."""
    if not isinstance(text, str):
        raise SemVerError(f"version must be a str, got {type(text).__name__}")
    match = _SEMVER_RE.fullmatch(text)
    if match is None:
        raise SemVerError(f"invalid semantic version: {text!r}")
    prerelease = match.group("prerelease")
    build = match.group("build")
    return SemVer(
        major=int(match.group("major")),
        minor=int(match.group("minor")),
        patch=int(match.group("patch")),
        prerelease=tuple(
            int(ident) if ident.isdigit() else ident
            for ident in prerelease.split(".")
        )
        if prerelease
        else (),
        build=tuple(build.split(".")) if build else (),
    )


def _coerce(value: str | SemVer) -> SemVer:
    return value if isinstance(value, SemVer) else parse_semver(value)


def compare_semver(left: str | SemVer, right: str | SemVer) -> int:
    """Return -1, 0 or 1 by SemVer precedence (build metadata is ignored)."""
    left_key = _coerce(left).precedence_key()
    right_key = _coerce(right).precedence_key()
    return (left_key > right_key) - (left_key < right_key)


def sort_semver(
    versions: Iterable[str | SemVer], *, reverse: bool = False
) -> list[SemVer]:
    """Parse and sort versions by precedence, ascending unless ``reverse``.

    Versions of equal precedence are ordered by their build identifiers so the
    output is independent of input order. Every item is validated before
    sorting; the first invalid item raises ``SemVerError`` naming its index.
    """
    if isinstance(versions, (str, bytes)):
        raise SemVerError("versions must be an iterable of versions, not a string")
    parsed: list[SemVer] = []
    for index, value in enumerate(versions):
        try:
            parsed.append(_coerce(value))
        except SemVerError as exc:
            raise SemVerError(f"item {index}: {exc}") from exc
    return sorted(
        parsed, key=lambda v: (v.precedence_key(), v.build), reverse=reverse
    )
