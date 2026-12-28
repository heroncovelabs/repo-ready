"""Strict SemVer 2.0.0 parsing, comparison and sorting (variant d28d-019).

Versions follow https://semver.org/spec/v2.0.0.html exactly: no leading
``v``, no surrounding whitespace, no leading zeros in numeric fields or
numeric prerelease identifiers, and no empty identifiers. Build metadata is
preserved but ignored for precedence, as the specification requires.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Union

__all__ = [
    "SemVer",
    "SemVerError",
    "compare_semver",
    "parse_semver",
    "sort_semver",
]

# ASCII classes only: ``\d`` would also accept non-ASCII Unicode digits.
_NUMERIC = r"(?:0|[1-9][0-9]*)"
_PRERELEASE_ID = rf"(?:{_NUMERIC}|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_BUILD_ID = r"[0-9A-Za-z-]+"

_SEMVER_RE = re.compile(
    rf"(?P<major>{_NUMERIC})\.(?P<minor>{_NUMERIC})\.(?P<patch>{_NUMERIC})"
    rf"(?:-(?P<prerelease>{_PRERELEASE_ID}(?:\.{_PRERELEASE_ID})*))?"
    rf"(?:\+(?P<build>{_BUILD_ID}(?:\.{_BUILD_ID})*))?"
)
_PRERELEASE_ID_RE = re.compile(_PRERELEASE_ID)
_BUILD_ID_RE = re.compile(_BUILD_ID)

# Prerelease identifier key: numeric identifiers sort before alphanumeric ones.
_IdentifierKey = tuple[int, Union[int, str]]
PrecedenceKey = tuple[int, int, int, tuple[int, tuple[_IdentifierKey, ...]]]


class SemVerError(ValueError):
    """Raised when a value is not a valid SemVer 2.0.0 version."""


@dataclass(frozen=True)
class SemVer:
    """A parsed SemVer 2.0.0 version.

    Dataclass equality is structural (build metadata included); use
    :func:`compare_semver` or :meth:`precedence_key` for spec precedence.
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
                raise SemVerError(f"{name} must be an int, got {type(value).__name__}")
            if value < 0:
                raise SemVerError(f"{name} must be non-negative, got {value}")
        _validate_identifiers("prerelease", self.prerelease, _PRERELEASE_ID_RE)
        _validate_identifiers("build", self.build, _BUILD_ID_RE)

    @property
    def is_prerelease(self) -> bool:
        return bool(self.prerelease)

    def precedence_key(self) -> PrecedenceKey:
        """Return a key whose ordering matches SemVer precedence."""
        if not self.prerelease:
            # A release outranks every prerelease of the same core version.
            return (self.major, self.minor, self.patch, (1, ()))
        identifiers = tuple(
            (0, int(part)) if part.isdigit() else (1, part) for part in self.prerelease
        )
        return (self.major, self.minor, self.patch, (0, identifiers))

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text


def _validate_identifiers(
    field: str, identifiers: tuple[str, ...], pattern: re.Pattern[str]
) -> None:
    if not isinstance(identifiers, tuple):
        raise SemVerError(f"{field} must be a tuple, got {type(identifiers).__name__}")
    for identifier in identifiers:
        if not isinstance(identifier, str) or not pattern.fullmatch(identifier):
            raise SemVerError(f"invalid {field} identifier: {identifier!r}")


def parse_semver(text: str) -> SemVer:
    """Parse ``text`` as a strict SemVer 2.0.0 version string."""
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
        prerelease=tuple(prerelease.split(".")) if prerelease else (),
        build=tuple(build.split(".")) if build else (),
    )


def _coerce(value: SemVer | str) -> SemVer:
    return value if isinstance(value, SemVer) else parse_semver(value)


def compare_semver(left: SemVer | str, right: SemVer | str) -> int:
    """Return -1, 0 or 1 by SemVer precedence; build metadata is ignored."""
    left_key = _coerce(left).precedence_key()
    right_key = _coerce(right).precedence_key()
    return (left_key > right_key) - (left_key < right_key)


def sort_semver(
    values: Iterable[SemVer | str], *, reverse: bool = False
) -> list[SemVer]:
    """Parse and sort versions by precedence.

    Versions of equal precedence (differing only in build metadata) are
    ordered by their string form, so the result never depends on input order.
    Every value is validated before sorting; the first invalid one raises.
    """
    if isinstance(values, (str, bytes)):
        raise SemVerError("values must be an iterable of versions, not a single string")
    parsed = [_coerce(value) for value in values]
    return sorted(
        parsed,
        key=lambda version: (version.precedence_key(), str(version)),
        reverse=reverse,
    )
