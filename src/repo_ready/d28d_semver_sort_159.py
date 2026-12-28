"""Parse, compare and sort full SemVer 2.0.0 version strings (variant d28d-159).

Pure standard library. Implements the grammar and precedence rules of
https://semver.org/spec/v2.0.0.html:

- ``MAJOR.MINOR.PATCH`` with non-negative integers and no leading zeros.
- Optional ``-prerelease``: dot-separated identifiers of ``[0-9A-Za-z-]``;
  numeric identifiers must not have leading zeros.
- Optional ``+build``: dot-separated identifiers of ``[0-9A-Za-z-]``
  (leading zeros allowed).

Precedence ignores build metadata. Numeric prerelease identifiers compare
numerically and rank below alphanumeric ones, which compare in ASCII order;
a larger set of identifiers wins when all preceding ones are equal, and a
release outranks any of its prereleases.

``sort_semver`` orders by precedence and breaks ties between versions that
differ only in build metadata by their canonical string, so the result does
not depend on input order.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Union

__all__ = [
    "SemVer",
    "SemVerError",
    "compare_semver",
    "parse_semver",
    "sort_semver",
]

_CORE_RE = re.compile(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)")
_IDENTIFIER_RE = re.compile(r"[0-9A-Za-z-]+")
_NUMERIC_RE = re.compile(r"[0-9]+")

VersionLike = Union["SemVer", str]
_PrereleaseKey = tuple[tuple[int, int, str], ...]
PrecedenceKey = tuple[int, int, int, int, _PrereleaseKey]


class SemVerError(ValueError):
    """Raised when a value is not a valid SemVer 2.0.0 version."""


def _check_identifiers(kind: str, identifiers: tuple[str, ...]) -> None:
    if not isinstance(identifiers, tuple):
        raise TypeError(f"{kind} must be a tuple of strings")
    for identifier in identifiers:
        if not isinstance(identifier, str):
            raise TypeError(f"{kind} identifiers must be strings, got {identifier!r}")
        if not _IDENTIFIER_RE.fullmatch(identifier):
            raise SemVerError(f"invalid {kind} identifier: {identifier!r}")
        if (
            kind == "prerelease"
            and _NUMERIC_RE.fullmatch(identifier)
            and len(identifier) > 1
            and identifier.startswith("0")
        ):
            raise SemVerError(f"numeric prerelease identifier has leading zero: {identifier!r}")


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
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{name} must be an int, got {value!r}")
            if value < 0:
                raise SemVerError(f"{name} must be non-negative, got {value}")
        _check_identifiers("prerelease", self.prerelease)
        _check_identifiers("build", self.build)

    @property
    def is_prerelease(self) -> bool:
        return bool(self.prerelease)

    @property
    def precedence_key(self) -> PrecedenceKey:
        """Tuple key whose natural ordering matches SemVer precedence."""
        prerelease: _PrereleaseKey = tuple(
            (0, int(identifier), "") if _NUMERIC_RE.fullmatch(identifier) else (1, 0, identifier)
            for identifier in self.prerelease
        )
        release_rank = 0 if self.prerelease else 1
        return (self.major, self.minor, self.patch, release_rank, prerelease)

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text


def _split_identifiers(kind: str, text: str) -> tuple[str, ...]:
    identifiers = tuple(text.split("."))
    if any(not identifier for identifier in identifiers):
        raise SemVerError(f"empty {kind} identifier in {text!r}")
    return identifiers


def parse_semver(text: str) -> SemVer:
    """Parse a strict SemVer 2.0.0 string (no ``v`` prefix, no whitespace)."""
    if not isinstance(text, str):
        raise TypeError(f"version must be a string, got {type(text).__name__}")
    if not text:
        raise SemVerError("version string is empty")

    remainder, plus, build_text = text.partition("+")
    if plus and not build_text:
        raise SemVerError(f"empty build metadata in {text!r}")
    core_text, dash, prerelease_text = remainder.partition("-")
    if dash and not prerelease_text:
        raise SemVerError(f"empty prerelease in {text!r}")

    match = _CORE_RE.fullmatch(core_text)
    if match is None:
        raise SemVerError(f"invalid version core in {text!r}")
    major, minor, patch = (int(part) for part in match.groups())

    prerelease = _split_identifiers("prerelease", prerelease_text) if dash else ()
    build = _split_identifiers("build", build_text) if plus else ()
    return SemVer(major, minor, patch, prerelease, build)


def _coerce(value: VersionLike) -> SemVer:
    return value if isinstance(value, SemVer) else parse_semver(value)


def compare_semver(left: VersionLike, right: VersionLike) -> int:
    """Return -1, 0 or 1 by SemVer precedence (build metadata ignored)."""
    left_key = _coerce(left).precedence_key
    right_key = _coerce(right).precedence_key
    return (left_key > right_key) - (left_key < right_key)


def sort_semver(versions: Iterable[VersionLike], *, reverse: bool = False) -> list[SemVer]:
    """Parse and sort versions by precedence, ascending unless ``reverse``.

    Raises ``SemVerError`` (or ``TypeError``) naming the index of the first
    malformed entry; an empty iterable yields an empty list.
    """
    parsed: list[SemVer] = []
    for index, value in enumerate(versions):
        try:
            parsed.append(_coerce(value))
        except SemVerError as exc:
            raise SemVerError(f"entry {index}: {exc}") from exc
        except TypeError as exc:
            raise TypeError(f"entry {index}: {exc}") from exc
    return sorted(parsed, key=lambda v: (v.precedence_key, str(v)), reverse=reverse)
