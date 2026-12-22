"""Semantic version parsing and range matching (^, ~, >=, <=, exact).

Pure standard library. Invalid input raises ``SemverError`` (a ``ValueError``).
Prerelease versions only match when ``include_prerelease`` is true.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "SemverError",
    "Version",
    "parse_version",
    "parse_range",
    "satisfies",
    "filter_versions",
    "max_satisfying",
    "sort_versions",
]

_NUM = r"(0|[1-9][0-9]*)"
_IDENT = r"[0-9A-Za-z-]+"
_VERSION_RE = re.compile(
    rf"^{_NUM}\.{_NUM}\.{_NUM}"
    rf"(?:-({_IDENT}(?:\.{_IDENT})*))?"
    rf"(?:\+({_IDENT}(?:\.{_IDENT})*))?$"
)


class SemverError(ValueError):
    """Raised for malformed versions or ranges."""


@dataclass(frozen=True)
class Version:
    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def _key(self) -> tuple:
        # A release sorts after any of its prereleases.
        pre = (
            (1,)
            if not self.prerelease
            else (0, *((0, int(p), "") if p.isdigit() else (1, 0, p) for p in self.prerelease))
        )
        return (self.major, self.minor, self.patch, pre)

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key() < other._key()

    def __le__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key() <= other._key()

    def __gt__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key() > other._key()

    def __ge__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key() >= other._key()

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text


def parse_version(text: object) -> Version:
    """Parse a strict ``MAJOR.MINOR.PATCH[-pre][+build]`` string."""
    if not isinstance(text, str):
        raise SemverError(f"version must be a string, got {type(text).__name__}")
    match = _VERSION_RE.match(text)
    if match is None:
        raise SemverError(f"invalid version: {text!r}")
    major, minor, patch, pre, build = match.groups()
    pre_parts = tuple(pre.split(".")) if pre else ()
    for part in pre_parts:
        if part.isdigit() and len(part) > 1 and part[0] == "0":
            raise SemverError(f"invalid version (numeric prerelease with leading zero): {text!r}")
    return Version(
        int(major), int(minor), int(patch), pre_parts, tuple(build.split(".")) if build else ()
    )


@dataclass(frozen=True)
class Range:
    """Half-open/closed bounds: ``lower`` inclusive, ``upper`` inclusive or exclusive."""

    operator: str
    base: Version
    lower: Version | None
    upper: Version | None
    upper_inclusive: bool

    def contains(self, version: Version) -> bool:
        if self.operator == "=":
            return version._key() == self.base._key()
        if self.lower is not None and version < self.lower:
            return False
        if self.upper is not None:
            if self.upper_inclusive:
                return version <= self.upper
            # Prereleases of the excluded upper release are also excluded.
            core = (version.major, version.minor, version.patch)
            if core == (self.upper.major, self.upper.minor, self.upper.patch):
                return False
            return version < self.upper
        return True


def parse_range(text: object) -> Range:
    """Parse ``^X.Y.Z``, ``~X.Y.Z``, ``>=X.Y.Z``, ``<=X.Y.Z``, ``=X.Y.Z`` or ``X.Y.Z``."""
    if not isinstance(text, str):
        raise SemverError(f"range must be a string, got {type(text).__name__}")
    if text != text.strip() or not text:
        raise SemverError(f"invalid range: {text!r}")
    for op in (">=", "<=", "^", "~", "="):
        if text.startswith(op):
            operator, body = op, text[len(op):]
            break
    else:
        operator, body = "=", text
    base = parse_version(body)
    core = Version(base.major, base.minor, base.patch, base.prerelease)
    if operator == "=":
        return Range("=", core, None, None, False)
    if operator == ">=":
        return Range(">=", core, core, None, False)
    if operator == "<=":
        return Range("<=", core, None, core, True)
    if operator == "~":
        upper = Version(base.major, base.minor + 1, 0)
    elif base.major > 0:
        upper = Version(base.major + 1, 0, 0)
    elif base.minor > 0:
        upper = Version(0, base.minor + 1, 0)
    else:
        upper = Version(0, 0, base.patch + 1)
    return Range(operator, core, core, upper, False)


def satisfies(version: object, range_text: object, include_prerelease: bool = False) -> bool:
    """Return True if ``version`` matches ``range_text``."""
    parsed = version if isinstance(version, Version) else parse_version(version)
    rng = parse_range(range_text)
    if parsed.prerelease and not include_prerelease:
        return False
    return rng.contains(parsed)


def sort_versions(versions: Iterable[object], reverse: bool = False) -> list[Version]:
    """Parse and sort versions deterministically (ties broken by full string)."""
    parsed = [v if isinstance(v, Version) else parse_version(v) for v in versions]
    return sorted(parsed, key=lambda v: (v._key(), str(v)), reverse=reverse)


def filter_versions(
    versions: Iterable[object], range_text: object, include_prerelease: bool = False
) -> list[Version]:
    """Return matching versions sorted ascending."""
    rng = parse_range(range_text)
    return [
        v
        for v in sort_versions(versions)
        if (include_prerelease or not v.prerelease) and rng.contains(v)
    ]


def max_satisfying(
    versions: Iterable[object], range_text: object, include_prerelease: bool = False
) -> Version | None:
    """Return the highest matching version, or ``None``."""
    matches = filter_versions(versions, range_text, include_prerelease)
    return matches[-1] if matches else None
