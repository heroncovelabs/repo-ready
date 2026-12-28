"""Parse, compare and sort full SemVer 2.0.0 version strings (variant d28d-129).

Pure standard library. ``parse_semver`` accepts exactly the grammar from
https://semver.org/spec/v2.0.0.html -- ``MAJOR.MINOR.PATCH`` with optional
``-PRERELEASE`` and ``+BUILD`` parts -- and raises ``SemVerError`` for
anything else (leading ``v``, surrounding whitespace, leading zeros in numeric
parts, empty identifiers, non-ASCII characters, non-string input).

Precedence follows section 11 of the spec: build metadata is ignored, a
prerelease version ranks below its release, numeric identifiers compare
numerically and rank below alphanumeric ones, and a longer prerelease wins
when all preceding identifiers are equal. ``sort_versions`` breaks precedence
ties by build metadata so its output does not depend on input order.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Union

__all__ = [
    "SemVer",
    "SemVerError",
    "compare_versions",
    "parse_semver",
    "precedence_key",
    "sort_versions",
]

_NUMERIC_RE = re.compile(r"0|[1-9][0-9]*")
_IDENTIFIER_RE = re.compile(r"[0-9A-Za-z-]+")

PrereleaseKey = tuple[tuple[int, int, str], ...]
PrecedenceKey = tuple[int, int, int, int, PrereleaseKey]


class SemVerError(ValueError):
    """Raised when a value is not a valid SemVer 2.0.0 version."""


@dataclass(frozen=True)
class SemVer:
    """A validated SemVer 2.0.0 version.

    Equality is structural (build metadata included); use ``compare_versions``
    or ``precedence_key`` for spec precedence, which ignores build metadata.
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
                raise SemVerError(f"{name} must be an int, got {value!r}")
            if value < 0:
                raise SemVerError(f"{name} must be non-negative, got {value}")
        _validate_identifiers(self.prerelease, "prerelease", numeric_strict=True)
        _validate_identifiers(self.build, "build", numeric_strict=False)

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


def _validate_identifiers(
    identifiers: object, label: str, *, numeric_strict: bool
) -> None:
    if not isinstance(identifiers, tuple):
        raise SemVerError(f"{label} must be a tuple of strings, got {identifiers!r}")
    for identifier in identifiers:
        if not isinstance(identifier, str) or not identifier:
            raise SemVerError(f"empty or non-string {label} identifier: {identifier!r}")
        if not _IDENTIFIER_RE.fullmatch(identifier):
            raise SemVerError(f"invalid {label} identifier: {identifier!r}")
        if (
            numeric_strict
            and identifier.isdigit()
            and not _NUMERIC_RE.fullmatch(identifier)
        ):
            raise SemVerError(
                f"numeric {label} identifier has leading zeros: {identifier!r}"
            )


def _parse_numeric(part: str, name: str, text: str) -> int:
    if not _NUMERIC_RE.fullmatch(part):
        raise SemVerError(f"invalid {name} component {part!r} in {text!r}")
    return int(part)


def _split_identifiers(part: str, label: str, text: str) -> tuple[str, ...]:
    if not part:
        raise SemVerError(f"empty {label} in {text!r}")
    return tuple(part.split("."))


def parse_semver(text: object) -> SemVer:
    """Parse a strict SemVer 2.0.0 string into a ``SemVer``."""
    if not isinstance(text, str):
        raise SemVerError(f"version must be a string, got {type(text).__name__}")
    if not text:
        raise SemVerError("version string is empty")

    rest, plus, build_part = text.partition("+")
    build = _split_identifiers(build_part, "build metadata", text) if plus else ()
    core, dash, pre_part = rest.partition("-")
    prerelease = _split_identifiers(pre_part, "prerelease", text) if dash else ()

    parts = core.split(".")
    if len(parts) != 3:
        raise SemVerError(f"expected MAJOR.MINOR.PATCH in {text!r}")
    major, minor, patch = (
        _parse_numeric(part, name, text)
        for part, name in zip(parts, ("major", "minor", "patch"))
    )
    try:
        return SemVer(major, minor, patch, prerelease, build)
    except SemVerError as exc:
        raise SemVerError(f"{exc} in {text!r}") from None


def precedence_key(version: SemVer) -> PrecedenceKey:
    """Return a sort key implementing SemVer precedence (build ignored)."""
    prerelease: PrereleaseKey = tuple(
        (0, int(identifier), "") if identifier.isdigit() else (1, 0, identifier)
        for identifier in version.prerelease
    )
    # A release (no prerelease) ranks above every prerelease of the same core.
    release_flag = 0 if version.prerelease else 1
    return (version.major, version.minor, version.patch, release_flag, prerelease)


def _coerce(value: Union[str, SemVer]) -> SemVer:
    return value if isinstance(value, SemVer) else parse_semver(value)


def compare_versions(left: Union[str, SemVer], right: Union[str, SemVer]) -> int:
    """Return -1, 0 or 1 comparing ``left`` and ``right`` by SemVer precedence."""
    left_key = precedence_key(_coerce(left))
    right_key = precedence_key(_coerce(right))
    return (left_key > right_key) - (left_key < right_key)


def sort_versions(
    values: Iterable[Union[str, SemVer]], *, reverse: bool = False
) -> list[SemVer]:
    """Parse and sort versions by precedence, ties broken by build metadata.

    Raises ``SemVerError`` naming the offending position for malformed input.
    """
    versions: list[SemVer] = []
    for index, value in enumerate(values):
        try:
            versions.append(_coerce(value))
        except SemVerError as exc:
            raise SemVerError(f"item {index}: {exc}") from None
    return sorted(
        versions,
        key=lambda version: (precedence_key(version), version.build),
        reverse=reverse,
    )
