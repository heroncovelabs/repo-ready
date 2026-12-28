"""Parse, compare and sort full SemVer 2.0.0 version strings (variant d28d-039).

Pure standard library. Parsing is strict and follows https://semver.org:

- ``MAJOR.MINOR.PATCH`` are non-negative integers without leading zeros.
- An optional prerelease follows ``-`` as dot-separated identifiers of
  ``[0-9A-Za-z-]``; numeric identifiers must not have leading zeros.
- Optional build metadata follows ``+`` as dot-separated identifiers of
  ``[0-9A-Za-z-]``; leading zeros are allowed.
- No ``v`` prefix, no surrounding whitespace, no empty identifiers.

``compare_semver`` implements SemVer precedence exactly, so build metadata is
ignored. ``sort_semver`` orders by precedence and breaks ties between versions
that differ only in build metadata by comparing their build identifiers, so
its output does not depend on input order.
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

_IDENTIFIER_RE = re.compile(r"[0-9A-Za-z-]+")
_NUMERIC_RE = re.compile(r"[0-9]+")


class SemVerError(ValueError):
    """Raised when a string is not a valid SemVer 2.0.0 version."""


@dataclass(frozen=True)
class SemVer:
    """A parsed SemVer 2.0.0 version."""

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

    def precedence_key(self) -> tuple:
        """Return a key whose ordering matches SemVer precedence."""
        # A release (no prerelease) outranks every prerelease of the same core.
        # Numeric identifiers rank below alphanumeric ones, and a shorter
        # identifier list ranks below a longer one sharing its prefix, which
        # is exactly how Python compares tuples.
        prerelease_key = tuple(
            (0, int(part), "") if _NUMERIC_RE.fullmatch(part) else (1, 0, part)
            for part in self.prerelease
        )
        return (
            self.major,
            self.minor,
            self.patch,
            0 if self.prerelease else 1,
            prerelease_key,
        )


def _parse_core_number(part: str, name: str, text: str) -> int:
    if not _NUMERIC_RE.fullmatch(part):
        raise SemVerError(f"{name} must be a non-negative integer in {text!r}")
    if len(part) > 1 and part[0] == "0":
        raise SemVerError(f"{name} must not have leading zeros in {text!r}")
    return int(part)


def _parse_identifiers(section: str, name: str, text: str) -> tuple[str, ...]:
    identifiers = tuple(section.split("."))
    for identifier in identifiers:
        if not identifier:
            raise SemVerError(f"empty {name} identifier in {text!r}")
        if not _IDENTIFIER_RE.fullmatch(identifier):
            raise SemVerError(
                f"invalid character in {name} identifier {identifier!r} in {text!r}"
            )
    return identifiers


def parse_semver(text: str) -> SemVer:
    """Parse ``text`` as a strict SemVer 2.0.0 version.

    Raises ``TypeError`` for non-string input and ``SemVerError`` for any
    string that is not a valid version.
    """
    if not isinstance(text, str):
        raise TypeError(f"version must be a str, not {type(text).__name__}")
    if not text:
        raise SemVerError("version string is empty")

    rest, plus, build_section = text.partition("+")
    if plus and not build_section:
        raise SemVerError(f"build metadata is empty in {text!r}")
    build = _parse_identifiers(build_section, "build", text) if plus else ()

    core, dash, prerelease_section = rest.partition("-")
    if dash and not prerelease_section:
        raise SemVerError(f"prerelease is empty in {text!r}")
    prerelease = (
        _parse_identifiers(prerelease_section, "prerelease", text) if dash else ()
    )
    for identifier in prerelease:
        is_numeric = _NUMERIC_RE.fullmatch(identifier) is not None
        if is_numeric and identifier.startswith("0") and identifier != "0":
            raise SemVerError(
                f"numeric prerelease identifier {identifier!r} has leading zeros"
                f" in {text!r}"
            )

    parts = core.split(".")
    if len(parts) != 3:
        raise SemVerError(f"expected MAJOR.MINOR.PATCH in {text!r}")
    major, minor, patch = (
        _parse_core_number(part, name, text)
        for part, name in zip(parts, ("major", "minor", "patch"))
    )
    return SemVer(major, minor, patch, prerelease, build)


def _coerce(version: SemVer | str) -> SemVer:
    return version if isinstance(version, SemVer) else parse_semver(version)


def compare_semver(left: SemVer | str, right: SemVer | str) -> int:
    """Return -1, 0 or 1 comparing SemVer precedence; build metadata is ignored."""
    left_key = _coerce(left).precedence_key()
    right_key = _coerce(right).precedence_key()
    return (left_key > right_key) - (left_key < right_key)


def sort_semver(
    versions: Iterable[SemVer | str], *, reverse: bool = False
) -> list[SemVer]:
    """Parse and sort ``versions`` by precedence, ascending unless ``reverse``.

    Versions of equal precedence are ordered by their build identifiers so the
    result is deterministic regardless of input order. A malformed entry raises
    ``SemVerError`` (or ``TypeError``) naming its index.
    """
    if isinstance(versions, (str, bytes)):
        raise TypeError("versions must be an iterable of versions, not a single string")
    parsed: list[SemVer] = []
    for index, version in enumerate(versions):
        try:
            parsed.append(_coerce(version))
        except SemVerError as exc:
            raise SemVerError(f"item {index}: {exc}") from exc
        except TypeError as exc:
            raise TypeError(f"item {index}: {exc}") from exc
    return sorted(
        parsed,
        key=lambda version: (version.precedence_key(), version.build),
        reverse=reverse,
    )
