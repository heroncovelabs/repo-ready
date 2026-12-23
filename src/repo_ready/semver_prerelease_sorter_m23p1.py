"""Parse SemVer 2.0 versions and sort them by precedence.

Build metadata is parsed but ignored for precedence. Invalid input raises
``InvalidVersionError`` (a ``ValueError``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

__all__ = ["InvalidVersionError", "SemVer", "parse_semver", "compare_semver", "sort_semvers"]

_NUM = r"(0|[1-9][0-9]*)"
_PRE_ID = r"(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_BUILD_ID = r"[0-9A-Za-z-]+"
_RE = re.compile(
    rf"^{_NUM}\.{_NUM}\.{_NUM}"
    rf"(?:-({_PRE_ID}(?:\.{_PRE_ID})*))?"
    rf"(?:\+({_BUILD_ID}(?:\.{_BUILD_ID})*))?$"
)


class InvalidVersionError(ValueError):
    """Raised when a version string is not valid SemVer 2.0."""


@dataclass(frozen=True)
class SemVer:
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


def parse_semver(text: str) -> SemVer:
    """Parse a strict SemVer 2.0 string (no ``v`` prefix, no whitespace)."""
    if not isinstance(text, str):
        raise InvalidVersionError(f"version must be a string, got {type(text).__name__}")
    m = _RE.match(text)
    if m is None or text.endswith("\n"):
        raise InvalidVersionError(f"invalid semantic version: {text!r}")
    pre = tuple(m.group(4).split(".")) if m.group(4) else ()
    build = tuple(m.group(5).split(".")) if m.group(5) else ()
    return SemVer(int(m.group(1)), int(m.group(2)), int(m.group(3)), pre, build)


def _pre_key(pre: tuple[str, ...]) -> tuple:
    # No prerelease ranks above any prerelease; numeric ids rank below
    # alphanumeric ones; a shorter list ranks below a longer equal-prefix one.
    if not pre:
        return (1,)
    return (0, tuple((0, int(p), "") if p.isdigit() else (1, 0, p) for p in pre))


def _key(v: SemVer) -> tuple:
    return (v.major, v.minor, v.patch, _pre_key(v.prerelease))


def compare_semver(a: str | SemVer, b: str | SemVer) -> int:
    """Return -1, 0 or 1 by SemVer precedence (build metadata ignored)."""
    ka = _key(a if isinstance(a, SemVer) else parse_semver(a))
    kb = _key(b if isinstance(b, SemVer) else parse_semver(b))
    return (ka > kb) - (ka < kb)


def sort_semvers(versions: Iterable[str | SemVer], reverse: bool = False) -> list[str]:
    """Return version strings sorted by precedence.

    Ties (differing only in build metadata) are broken by the string form so
    output is deterministic. Raises ``InvalidVersionError`` on bad input.
    """
    parsed = [v if isinstance(v, SemVer) else parse_semver(v) for v in versions]
    parsed.sort(key=lambda v: (_key(v), str(v)), reverse=reverse)
    return [str(v) for v in parsed]
