"""Parse, compare and sort full SemVer 2.0.0 version strings (variant d28d-049).

Pure standard library. Versions are parsed strictly per https://semver.org:

- ``MAJOR.MINOR.PATCH`` with non-negative integers and no leading zeros.
- Optional ``-prerelease``: dot-separated identifiers of ``[0-9A-Za-z-]``;
  numeric identifiers must not have leading zeros.
- Optional ``+build`` metadata: dot-separated identifiers of ``[0-9A-Za-z-]``.
- No ``v`` prefix, no surrounding whitespace, no empty identifiers.

``compare_semver`` implements SemVer precedence, which ignores build
metadata. ``sort_semver`` orders by precedence and breaks ties between
versions that differ only in build metadata by comparing their build
identifiers lexically, so the output does not depend on input order.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Union

__all__ = ["SemVer", "compare_semver", "parse_semver", "sort_semver"]

_NUMERIC = r"0|[1-9][0-9]*"
_IDENT = r"[0-9A-Za-z-]+"
_PRE_IDENT = rf"(?:{_NUMERIC}|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_SEMVER_RE = re.compile(
    rf"(?P<major>{_NUMERIC})\.(?P<minor>{_NUMERIC})\.(?P<patch>{_NUMERIC})"
    rf"(?:-(?P<prerelease>{_PRE_IDENT}(?:\.{_PRE_IDENT})*))?"
    rf"(?:\+(?P<build>{_IDENT}(?:\.{_IDENT})*))?"
)

_IdentKey = tuple[int, int, str]
_Key = tuple[int, int, int, int, tuple[_IdentKey, ...]]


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

    def precedence_key(self) -> _Key:
        """Return a key whose natural ordering is SemVer precedence."""
        # A release (no prerelease) has higher precedence than any prerelease.
        is_release = 0 if self.prerelease else 1
        return (
            self.major,
            self.minor,
            self.patch,
            is_release,
            tuple(_identifier_key(part) for part in self.prerelease),
        )


def _identifier_key(identifier: str) -> _IdentKey:
    # Numeric identifiers sort numerically and before alphanumeric ones,
    # which sort lexically in ASCII order.
    if identifier.isdigit():
        return (0, int(identifier), "")
    return (1, 0, identifier)


def parse_semver(text: str) -> SemVer:
    """Parse ``text`` as a strict SemVer 2.0.0 string.

    Raises ``TypeError`` for non-string input and ``ValueError`` for
    malformed versions.
    """
    if not isinstance(text, str):
        raise TypeError(f"version must be a str, got {type(text).__name__}")
    if not text.isascii():
        raise ValueError(f"invalid semantic version: {text!r}")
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
    return version if isinstance(version, SemVer) else parse_semver(version)


def compare_semver(left: Union[str, SemVer], right: Union[str, SemVer]) -> int:
    """Return -1, 0 or 1 comparing ``left`` and ``right`` by SemVer precedence.

    Build metadata is ignored, so ``1.0.0+a`` and ``1.0.0+b`` compare equal.
    """
    left_key = _coerce(left).precedence_key()
    right_key = _coerce(right).precedence_key()
    return (left_key > right_key) - (left_key < right_key)


def sort_semver(
    versions: Iterable[Union[str, SemVer]], *, reverse: bool = False
) -> list[SemVer]:
    """Return ``versions`` parsed and sorted by SemVer precedence.

    Versions with equal precedence are ordered by their build identifiers
    (lexically) so the result is deterministic. Every item is validated
    before sorting; the first malformed item raises ``ValueError`` (or
    ``TypeError``) naming its index.
    """
    if isinstance(versions, (str, bytes)):
        raise TypeError("versions must be an iterable of versions, not a single string")
    parsed: list[SemVer] = []
    for index, item in enumerate(versions):
        try:
            parsed.append(_coerce(item))
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"item {index}: {exc}") from exc
    return sorted(parsed, key=lambda v: (v.precedence_key(), v.build), reverse=reverse)
