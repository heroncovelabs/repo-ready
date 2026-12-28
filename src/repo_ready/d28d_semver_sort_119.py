"""Strict SemVer 2.0.0 parsing, precedence comparison and sorting (stdlib only).

Precedence follows the SemVer 2.0.0 specification:

* major, minor and patch are compared numerically;
* a version with a prerelease has lower precedence than the same release;
* prerelease identifiers are compared left to right: numeric identifiers
  compare numerically and sort before alphanumeric ones, alphanumeric
  identifiers compare in ASCII order, and a shorter identifier list sorts
  first when all shared identifiers are equal;
* build metadata is ignored for precedence and equality.

Sorting is deterministic: versions with equal precedence are ordered by their
build metadata so that the output never depends on the input order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Union

__all__ = [
    "SemVer",
    "compare_semver",
    "parse_semver",
    "sort_semvers",
]

_NUMERIC = r"0|[1-9][0-9]*"
_PRERELEASE_ID = r"(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_BUILD_ID = r"[0-9A-Za-z-]+"
_SEMVER_RE = re.compile(
    rf"(?P<major>{_NUMERIC})\.(?P<minor>{_NUMERIC})\.(?P<patch>{_NUMERIC})"
    rf"(?:-(?P<prerelease>{_PRERELEASE_ID}(?:\.{_PRERELEASE_ID})*))?"
    rf"(?:\+(?P<build>{_BUILD_ID}(?:\.{_BUILD_ID})*))?"
)
_PRERELEASE_ID_RE = re.compile(rf"{_PRERELEASE_ID}")
_BUILD_ID_RE = re.compile(_BUILD_ID)
_NUMERIC_ID_RE = re.compile(r"[0-9]+")

_PrecedenceKey = tuple[int, int, int, int, tuple]


def _validate_component(name: str, value: object) -> None:
    if type(value) is not int:
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")


def _validate_identifiers(
    name: str, identifiers: object, pattern: re.Pattern[str]
) -> None:
    if type(identifiers) is not tuple:
        raise TypeError(f"{name} must be a tuple of str, got {type(identifiers).__name__}")
    for identifier in identifiers:
        if type(identifier) is not str:
            raise TypeError(f"{name} entries must be str, got {type(identifier).__name__}")
        if pattern.fullmatch(identifier) is None:
            raise ValueError(f"invalid {name} identifier: {identifier!r}")


@dataclass(frozen=True, eq=False)
class SemVer:
    """An immutable SemVer 2.0.0 version.

    Equality, hashing and ordering ignore ``build`` metadata, as the
    specification requires. ``str()`` returns the canonical form.
    """

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _validate_component("major", self.major)
        _validate_component("minor", self.minor)
        _validate_component("patch", self.patch)
        _validate_identifiers("prerelease", self.prerelease, _PRERELEASE_ID_RE)
        _validate_identifiers("build", self.build, _BUILD_ID_RE)

    @property
    def is_prerelease(self) -> bool:
        return bool(self.prerelease)

    def _key(self) -> _PrecedenceKey:
        return _precedence_key(self)

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SemVer):
            return NotImplemented
        return self._key() == other._key()

    def __hash__(self) -> int:
        return hash(self._key())

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, SemVer):
            return NotImplemented
        return self._key() < other._key()

    def __le__(self, other: object) -> bool:
        if not isinstance(other, SemVer):
            return NotImplemented
        return self._key() <= other._key()

    def __gt__(self, other: object) -> bool:
        if not isinstance(other, SemVer):
            return NotImplemented
        return self._key() > other._key()

    def __ge__(self, other: object) -> bool:
        if not isinstance(other, SemVer):
            return NotImplemented
        return self._key() >= other._key()


def _identifier_key(identifier: str) -> tuple[int, int, str]:
    if _NUMERIC_ID_RE.fullmatch(identifier):
        return (0, int(identifier), "")
    return (1, 0, identifier)


def _precedence_key(version: SemVer) -> _PrecedenceKey:
    if not version.prerelease:
        # Flag 1 sorts after the prerelease flag 0, so a release comes after
        # every prerelease of the same core version.
        return (version.major, version.minor, version.patch, 1, ())
    return (
        version.major,
        version.minor,
        version.patch,
        0,
        tuple(_identifier_key(i) for i in version.prerelease),
    )


def parse_semver(text: str) -> SemVer:
    """Parse a strict SemVer 2.0.0 string.

    Raises TypeError if ``text`` is not a str, and ValueError if it is not a
    valid SemVer string (for example a leading ``v``, surrounding whitespace,
    leading zeros, or empty identifiers).
    """
    if type(text) is not str:
        raise TypeError(f"version must be a str, got {type(text).__name__}")
    match = _SEMVER_RE.fullmatch(text)
    if match is None:
        raise ValueError(f"invalid SemVer string: {text!r}")
    prerelease = match.group("prerelease")
    build = match.group("build")
    return SemVer(
        major=int(match.group("major")),
        minor=int(match.group("minor")),
        patch=int(match.group("patch")),
        prerelease=tuple(prerelease.split(".")) if prerelease else (),
        build=tuple(build.split(".")) if build else (),
    )


def compare_semver(left: SemVer, right: SemVer) -> int:
    """Return -1, 0 or 1 according to SemVer precedence of ``left`` vs ``right``."""
    if not isinstance(left, SemVer):
        raise TypeError(f"left must be SemVer, got {type(left).__name__}")
    if not isinstance(right, SemVer):
        raise TypeError(f"right must be SemVer, got {type(right).__name__}")
    left_key = left._key()
    right_key = right._key()
    if left_key < right_key:
        return -1
    if left_key > right_key:
        return 1
    return 0


def sort_semvers(versions: Iterable[Union[SemVer, str]]) -> list[SemVer]:
    """Parse (if needed) and sort versions in ascending SemVer precedence.

    Versions with equal precedence are ordered by their build metadata, so the
    result is fully deterministic regardless of input order. Any malformed
    entry raises and nothing is returned.
    """
    if isinstance(versions, (str, bytes)):
        raise TypeError("versions must be an iterable of SemVer or str, not a single string")
    parsed: list[SemVer] = []
    for item in versions:
        if isinstance(item, SemVer):
            parsed.append(item)
        elif isinstance(item, str):
            parsed.append(parse_semver(item))
        else:
            raise TypeError(f"expected SemVer or str, got {type(item).__name__}")
    return sorted(parsed, key=lambda v: (v._key(), v.build))
