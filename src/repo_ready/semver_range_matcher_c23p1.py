"""Semantic version parsing and range matching.

Pure standard library. Versions follow SemVer 2.0.0
(``MAJOR.MINOR.PATCH[-PRERELEASE][+BUILD]``, no leading zeros, no ``v``
prefix). Ranges are one or more whitespace-separated comparators, all of which
must match (logical AND). Supported comparators:

- ``1.2.3`` or ``=1.2.3``: exact precedence match (build metadata ignored).
- ``>=1.2.3`` / ``<=1.2.3``: inclusive bounds by SemVer precedence.
- ``~1.2.3``: ``>=1.2.3`` and below ``1.3.0``.
- ``^1.2.3``: ``>=1.2.3`` and below the next change of the left-most non-zero
  component (``^1.2.3`` < ``2.0.0``, ``^0.2.3`` < ``0.3.0``,
  ``^0.0.3`` < ``0.0.4``).

The exclusive upper bound of ``~`` and ``^`` compares the release core only, so
pre-releases of the bound (e.g. ``2.0.0-rc.1`` for ``^1.2.3``) do not match.

Invalid input raises ``TypeError`` for non-strings and ``SemverError`` (a
``ValueError``) for malformed versions or ranges. Sorting is total and
deterministic: ties in precedence are broken by build metadata.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "SemverError",
    "Version",
    "compare_versions",
    "filter_satisfying",
    "max_satisfying",
    "parse_range",
    "parse_version",
    "satisfies",
    "sort_versions",
]

_NUM = r"0|[1-9][0-9]*"
_PRE_ID = r"(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_BUILD_ID = r"[0-9A-Za-z-]+"
_VERSION_RE = re.compile(
    rf"^({_NUM})\.({_NUM})\.({_NUM})"
    rf"(?:-({_PRE_ID}(?:\.{_PRE_ID})*))?"
    rf"(?:\+({_BUILD_ID}(?:\.{_BUILD_ID})*))?$"
)
_COMPARATOR_RE = re.compile(r"^(\^|~|>=|<=|=)?(.+)$")


class SemverError(ValueError):
    """Raised for malformed version or range strings."""


@dataclass(frozen=True)
class Version:
    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    @property
    def core(self) -> tuple[int, int, int]:
        return self.major, self.minor, self.patch

    def __str__(self) -> str:
        text = "{}.{}.{}".format(*self.core)
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text


@dataclass(frozen=True)
class _Comparator:
    op: str
    version: Version
    upper: tuple[int, int, int] | None = None

    def test(self, version: Version) -> bool:
        cmp = compare_versions(version, self.version)
        if self.op == "=":
            return cmp == 0
        if self.op == "<=":
            return cmp <= 0
        if cmp < 0:
            return False
        if self.op == ">=":
            return True
        # "^" and "~": exclusive upper bound on the release core.
        assert self.upper is not None
        return version.core < self.upper


def _require_str(value: object, what: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{what} must be a str, got {type(value).__name__}")
    return value


def parse_version(text: str) -> Version:
    """Parse a strict SemVer 2.0.0 string into a ``Version``."""
    _require_str(text, "version")
    match = _VERSION_RE.match(text)
    if match is None:
        raise SemverError(f"invalid version: {text!r}")
    major, minor, patch, pre, build = match.groups()
    return Version(
        int(major),
        int(minor),
        int(patch),
        tuple(pre.split(".")) if pre else (),
        tuple(build.split(".")) if build else (),
    )


def _precedence_key(version: Version) -> tuple:
    pre_key = tuple(
        (0, int(ident), "") if ident.isdigit() else (1, 0, ident)
        for ident in version.prerelease
    )
    # A release (no pre-release) sorts after all of its pre-releases.
    return (*version.core, not version.prerelease, pre_key)


def compare_versions(a: Version | str, b: Version | str) -> int:
    """Return -1, 0 or 1 by SemVer precedence (build metadata ignored)."""
    key_a = _precedence_key(_coerce(a))
    key_b = _precedence_key(_coerce(b))
    return (key_a > key_b) - (key_a < key_b)


def _coerce(value: Version | str) -> Version:
    if isinstance(value, Version):
        return value
    return parse_version(value)


def _upper_bound(op: str, version: Version) -> tuple[int, int, int] | None:
    major, minor, patch = version.core
    if op == "~":
        return major, minor + 1, 0
    if op == "^":
        if major:
            return major + 1, 0, 0
        if minor:
            return 0, minor + 1, 0
        return 0, 0, patch + 1
    return None


def parse_range(text: str) -> tuple[_Comparator, ...]:
    """Parse a whitespace-separated set of comparators (logical AND)."""
    _require_str(text, "range")
    parts = text.split()
    if not parts:
        raise SemverError("empty range")
    comparators = []
    for part in parts:
        match = _COMPARATOR_RE.match(part)
        assert match is not None  # ``.+`` matches any non-empty token
        op, raw_version = match.group(1) or "=", match.group(2)
        try:
            version = parse_version(raw_version)
        except SemverError:
            raise SemverError(f"invalid comparator {part!r} in range {text!r}") from None
        comparators.append(_Comparator(op, version, _upper_bound(op, version)))
    return tuple(comparators)


def satisfies(version: Version | str, range_text: str) -> bool:
    """Return True if ``version`` matches every comparator in ``range_text``."""
    parsed = _coerce(version)
    return all(comparator.test(parsed) for comparator in parse_range(range_text))


def _sort_key(version: Version) -> tuple:
    return (_precedence_key(version), version.build)


def sort_versions(versions: Iterable[Version | str]) -> list[Version]:
    """Sort ascending by precedence; equal precedence is ordered by build."""
    return sorted((_coerce(v) for v in versions), key=_sort_key)


def filter_satisfying(versions: Iterable[Version | str], range_text: str) -> list[Version]:
    """Return the versions matching ``range_text``, sorted ascending."""
    comparators = parse_range(range_text)
    return [
        v for v in sort_versions(versions) if all(c.test(v) for c in comparators)
    ]


def max_satisfying(versions: Iterable[Version | str], range_text: str) -> Version | None:
    """Return the highest version matching ``range_text``, or None."""
    matching = filter_satisfying(versions, range_text)
    return matching[-1] if matching else None
