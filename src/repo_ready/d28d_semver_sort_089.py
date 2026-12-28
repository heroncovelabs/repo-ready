"""Strict SemVer 2.0.0 parsing, comparison and sorting (variant d28d-089).

``parse_semver`` turns a full SemVer string such as ``1.2.3-rc.1+build.5`` into
a frozen :class:`SemVer` record.  ``compare_semver`` and ``sort_semver`` follow
the precedence rules of the SemVer 2.0.0 specification: build metadata is
ignored for precedence, and a prerelease sorts before the release it precedes.

Validation is strict: no leading ``v``, no surrounding whitespace, no leading
zeros in numeric components or prerelease numerics, and no empty identifiers.
Wrong argument types raise ``TypeError``; malformed version strings and invalid
field values raise :class:`SemVerError` (a ``ValueError`` subclass).  Only the
standard library is used, and every result is deterministic.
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


class SemVerError(ValueError):
    """Raised for malformed SemVer strings or invalid SemVer field values."""


_NUMERIC = r"0|[1-9][0-9]*"
_CORE_RE = re.compile(rf"({_NUMERIC})\.({_NUMERIC})\.({_NUMERIC})", re.ASCII)
# Prerelease identifiers: numeric without leading zeros, or alphanumeric that
# contains at least one letter or hyphen (so "01" is not an alphanumeric ID).
_PRERELEASE_ID_RE = re.compile(rf"{_NUMERIC}|[0-9]*[A-Za-z-][0-9A-Za-z-]*", re.ASCII)
_NUMERIC_ID_RE = re.compile(_NUMERIC, re.ASCII)
_BUILD_ID_RE = re.compile(r"[0-9A-Za-z-]+", re.ASCII)


@dataclass(frozen=True)
class SemVer:
    """An immutable, validated SemVer 2.0.0 version.

    ``prerelease`` and ``build`` are tuples of identifier strings; an empty
    tuple means the field is absent.  Construction validates every field, so
    an instance is always a legal version.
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
                raise TypeError(f"{name} must be an int, not {type(value).__name__}")
            if value < 0:
                raise SemVerError(f"{name} must be non-negative, got {value}")
        for name, pattern in (("prerelease", _PRERELEASE_ID_RE), ("build", _BUILD_ID_RE)):
            identifiers = getattr(self, name)
            if not isinstance(identifiers, tuple):
                raise TypeError(f"{name} must be a tuple of str, not {type(identifiers).__name__}")
            for identifier in identifiers:
                if not isinstance(identifier, str):
                    raise TypeError(f"{name} identifiers must be str, not {type(identifier).__name__}")
                if pattern.fullmatch(identifier) is None:
                    raise SemVerError(f"invalid {name} identifier: {identifier!r}")

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text


def parse_semver(text: object) -> SemVer:
    """Parse a full SemVer 2.0.0 string into a :class:`SemVer`.

    Raises ``TypeError`` if ``text`` is not a ``str`` and :class:`SemVerError`
    if it is not a valid SemVer 2.0.0 version.
    """
    if not isinstance(text, str):
        raise TypeError(f"version must be a str, not {type(text).__name__}")
    core_and_pre, plus, build_part = text.partition("+")
    core_text, dash, pre_part = core_and_pre.partition("-")
    core = _CORE_RE.fullmatch(core_text)
    if core is None:
        raise SemVerError(f"invalid SemVer core in {text!r}")
    prerelease: tuple[str, ...] = ()
    if dash:
        prerelease = tuple(pre_part.split("."))
        for identifier in prerelease:
            if _PRERELEASE_ID_RE.fullmatch(identifier) is None:
                raise SemVerError(f"invalid prerelease identifier {identifier!r} in {text!r}")
    build: tuple[str, ...] = ()
    if plus:
        build = tuple(build_part.split("."))
        for identifier in build:
            if _BUILD_ID_RE.fullmatch(identifier) is None:
                raise SemVerError(f"invalid build identifier {identifier!r} in {text!r}")
    try:
        major, minor, patch = (int(core.group(i)) for i in (1, 2, 3))
    except ValueError as exc:  # interpreter limit on int-string conversion
        raise SemVerError(f"numeric component out of range in {text!r}") from exc
    return SemVer(major=major, minor=minor, patch=patch, prerelease=prerelease, build=build)


def _coerce(version: object) -> SemVer:
    """Accept a SemVer or a SemVer string; reject anything else."""
    if isinstance(version, SemVer):
        return version
    if isinstance(version, str):
        return parse_semver(version)
    raise TypeError(f"version must be a SemVer or str, not {type(version).__name__}")


def _identifier_key(identifier: str) -> tuple[int, int, str]:
    """Order prerelease identifiers: numeric (by value) before alphanumeric (ASCII)."""
    if _NUMERIC_ID_RE.fullmatch(identifier) is not None:
        # Compare by length then digits: no int() conversion, so no size limit.
        return (0, len(identifier), identifier)
    return (1, 0, identifier)


def _precedence_key(version: SemVer) -> tuple:
    """Key implementing SemVer precedence; build metadata is excluded."""
    numbers = (version.major, version.minor, version.patch)
    if not version.prerelease:
        return (numbers, 1, ())
    return (numbers, 0, tuple(_identifier_key(i) for i in version.prerelease))


def compare_semver(left: Union[SemVer, str], right: Union[SemVer, str]) -> int:
    """Compare two versions by SemVer precedence.

    Returns -1, 0 or 1.  Build metadata is ignored, so ``1.0.0+a`` and
    ``1.0.0+b`` compare equal.  Accepts :class:`SemVer` or SemVer strings.
    """
    left_key = _precedence_key(_coerce(left))
    right_key = _precedence_key(_coerce(right))
    if left_key < right_key:
        return -1
    if left_key > right_key:
        return 1
    return 0


def sort_semver(versions: Iterable[Union[SemVer, str]], *, descending: bool = False) -> list[SemVer]:
    """Return the versions sorted by SemVer precedence, lowest first by default.

    Accepts an iterable of :class:`SemVer` and/or SemVer strings.  Versions
    with equal precedence are ordered by build metadata, so the output does not
    depend on input order.  An empty iterable gives an empty list.
    """
    if isinstance(versions, (str, bytes, SemVer)) or not isinstance(versions, Iterable):
        raise TypeError("versions must be an iterable of SemVer or str")
    if not isinstance(descending, bool):
        raise TypeError(f"descending must be a bool, not {type(descending).__name__}")
    parsed = [_coerce(item) for item in versions]
    parsed.sort(key=lambda v: (_precedence_key(v), v.build), reverse=descending)
    return parsed
