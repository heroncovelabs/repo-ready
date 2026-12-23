"""Parse SemVer 2.0 versions and sort them by precedence."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

_IDENT = r"[0-9A-Za-z-]+"
_NUM = r"(0|[1-9][0-9]*)"
_SEMVER_RE = re.compile(
    rf"^{_NUM}\.{_NUM}\.{_NUM}"
    rf"(?:-({_IDENT}(?:\.{_IDENT})*))?"
    rf"(?:\+({_IDENT}(?:\.{_IDENT})*))?$"
)


class SemVerError(ValueError):
    """Raised when a version string is invalid."""


@dataclass(frozen=True)
class SemVer:
    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def __str__(self) -> str:
        out = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            out += "-" + ".".join(self.prerelease)
        if self.build:
            out += "+" + ".".join(self.build)
        return out


def parse_semver(text: str) -> SemVer:
    """Parse a strict SemVer 2.0 string; raise SemVerError if invalid."""
    if not isinstance(text, str):
        raise SemVerError(f"version must be a string, got {type(text).__name__}")
    match = _SEMVER_RE.match(text)
    if match is None or text.endswith("\n"):
        raise SemVerError(f"invalid semantic version: {text!r}")
    major, minor, patch, pre, build = match.groups()
    pre_ids = tuple(pre.split(".")) if pre else ()
    for ident in pre_ids:
        if ident.isdigit() and len(ident) > 1 and ident[0] == "0":
            raise SemVerError(f"numeric prerelease identifier has leading zero: {text!r}")
    build_ids = tuple(build.split(".")) if build else ()
    return SemVer(int(major), int(minor), int(patch), pre_ids, build_ids)


def _pre_key(ids: tuple[str, ...]) -> tuple:
    # No prerelease sorts after any prerelease; numeric < alphanumeric.
    if not ids:
        return (1,)
    parts = tuple((0, int(i), "") if i.isdigit() else (1, 0, i) for i in ids)
    return (0, parts)


def sort_key(version: SemVer) -> tuple:
    """Precedence key; build metadata is ignored."""
    return (version.major, version.minor, version.patch, _pre_key(version.prerelease))


def compare_semver(a: str | SemVer, b: str | SemVer) -> int:
    """Return -1, 0 or 1 by SemVer precedence."""
    ka = sort_key(a if isinstance(a, SemVer) else parse_semver(a))
    kb = sort_key(b if isinstance(b, SemVer) else parse_semver(b))
    return (ka > kb) - (ka < kb)


def sort_versions(versions: Iterable[str], *, reverse: bool = False) -> list[str]:
    """Sort version strings by precedence.

    Ties (equal precedence, differing build metadata) are broken by the
    original string so output is deterministic.
    """
    parsed = [(parse_semver(v), v) for v in versions]
    parsed.sort(key=lambda p: (sort_key(p[0]), p[1]), reverse=reverse)
    return [v for _, v in parsed]
