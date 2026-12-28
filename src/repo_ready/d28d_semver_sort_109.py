"""Strict SemVer 2.0.0 parsing, comparison and sorting (variant d28d-109).

``parse_semver`` turns a string such as ``"1.2.3-rc.1+build.5"`` into a frozen
:class:`SemVer` record.  ``compare_semver`` orders two records by SemVer
precedence, and ``semver_sort`` sorts many of them deterministically.

Precedence follows the SemVer 2.0.0 specification: major, minor and patch are
compared numerically; a version with a prerelease has lower precedence than the
same version without one; prerelease identifiers are compared one by one, with
numeric identifiers compared as integers, alphanumeric identifiers compared in
ASCII order, numeric identifiers ranking below alphanumeric ones, and a longer
list ranking above a shorter one when all leading identifiers are equal.  Build
metadata never affects precedence.

Invalid input is rejected instead of being coerced: wrong argument types raise
``TypeError`` and malformed version strings or records raise ``ValueError``.
Only the standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

__all__ = [
    "SemVer",
    "compare_semver",
    "parse_semver",
    "semver_sort",
]

_NUMERIC_ID = r"0|[1-9][0-9]*"
_ALNUM_ID = r"[0-9]*[A-Za-z-][0-9A-Za-z-]*"
_PRERELEASE_ID = rf"(?:{_NUMERIC_ID}|{_ALNUM_ID})"
_BUILD_ID = r"[0-9A-Za-z-]+"

_SEMVER_RE = re.compile(
    rf"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)"
    rf"(?:-({_PRERELEASE_ID}(?:\.{_PRERELEASE_ID})*))?"
    rf"(?:\+({_BUILD_ID}(?:\.{_BUILD_ID})*))?"
)
_NUMERIC_ID_RE = re.compile(_NUMERIC_ID)
_PRERELEASE_ID_RE = re.compile(_PRERELEASE_ID)
_BUILD_ID_RE = re.compile(_BUILD_ID)

# Python refuses to convert decimal strings longer than this to int; SemVer
# components beyond it are rejected with a clear ValueError instead.
_MAX_COMPONENT_DIGITS = 4300
_MAX_COMPONENT_VALUE = 10**_MAX_COMPONENT_DIGITS

_PrereleaseKey = tuple[tuple[int, int, str], ...]
_SortKey = tuple[int, int, int, int, _PrereleaseKey, tuple[str, ...]]


@dataclass(frozen=True, slots=True)
class SemVer:
    """An immutable, validated SemVer 2.0.0 version.

    ``prerelease`` and ``build`` hold the dot-separated identifiers without the
    leading ``-`` or ``+``; an empty tuple means the part is absent.  Direct
    construction is validated the same way as :func:`parse_semver`.
    """

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = field(default=())
    build: tuple[str, ...] = field(default=())

    def __post_init__(self) -> None:
        for name in ("major", "minor", "patch"):
            value = getattr(self, name)
            if type(value) is not int:
                raise TypeError(f"{name} must be an int, not {type(value).__name__}")
            if value < 0:
                raise ValueError(f"{name} must be non-negative, got {value}")
            if value >= _MAX_COMPONENT_VALUE:
                raise ValueError(f"{name} is too large")
        _check_identifiers("prerelease", self.prerelease, _PRERELEASE_ID_RE)
        _check_identifiers("build", self.build, _BUILD_ID_RE)

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text


def _check_identifiers(name: str, values: object, pattern: re.Pattern[str]) -> None:
    if type(values) is not tuple:
        raise TypeError(f"{name} must be a tuple of str, not {type(values).__name__}")
    for item in values:
        if type(item) is not str:
            raise TypeError(f"{name} identifiers must be str, not {type(item).__name__}")
        if not pattern.fullmatch(item):
            raise ValueError(f"invalid {name} identifier: {item!r}")


def _check_str(value: object, label: str) -> str:
    if type(value) is not str:
        raise TypeError(f"{label} must be a str, not {type(value).__name__}")
    return value


def _to_int(text: str, label: str) -> int:
    if len(text) > _MAX_COMPONENT_DIGITS:
        raise ValueError(f"{label} is too large")
    return int(text)


def parse_semver(text: str) -> SemVer:
    """Parse a strict SemVer 2.0.0 string into a :class:`SemVer`.

    Leading ``v``, surrounding whitespace, leading zeros in numeric components
    and empty identifiers are all rejected.

    Raises:
        TypeError: if ``text`` is not a ``str``.
        ValueError: if ``text`` is not a valid SemVer 2.0.0 version.
    """
    _check_str(text, "version")
    match = _SEMVER_RE.fullmatch(text)
    if match is None:
        raise ValueError(f"invalid SemVer 2.0.0 version: {text!r}")
    major, minor, patch, pre, build = match.groups()
    return SemVer(
        major=_to_int(match.group(1), "major"),
        minor=_to_int(match.group(2), "minor"),
        patch=_to_int(match.group(3), "patch"),
        prerelease=tuple(pre.split(".")) if pre else (),
        build=tuple(build.split(".")) if build else (),
    )


def _as_semver(value: object, label: str) -> SemVer:
    if isinstance(value, SemVer):
        return value
    if isinstance(value, str):
        return parse_semver(value)
    raise TypeError(f"{label} must be a SemVer or str, not {type(value).__name__}")


def _prerelease_key(identifiers: tuple[str, ...]) -> _PrereleaseKey:
    key: list[tuple[int, int, str]] = []
    for ident in identifiers:
        if _NUMERIC_ID_RE.fullmatch(ident):
            key.append((0, int(ident), ""))
        else:
            key.append((1, 0, ident))
    return tuple(key)


def _precedence_key(version: SemVer) -> _SortKey:
    # A release (no prerelease) gets flag 1 so it outranks any prerelease with
    # the same core version, whose flag is 0.
    if version.prerelease:
        flag, pre = 0, _prerelease_key(version.prerelease)
    else:
        flag, pre = 1, ()
    return (version.major, version.minor, version.patch, flag, pre, version.build)


def compare_semver(left: object, right: object) -> int:
    """Compare two versions by SemVer precedence.

    Each argument may be a :class:`SemVer` or a valid SemVer string.  Returns
    ``-1``, ``0`` or ``1``.  Build metadata is ignored, so ``1.0.0+a`` and
    ``1.0.0+b`` compare equal.

    Raises:
        TypeError: if an argument is neither ``SemVer`` nor ``str``.
        ValueError: if a string argument is not valid SemVer.
    """
    a = _precedence_key(_as_semver(left, "left"))
    b = _precedence_key(_as_semver(right, "right"))
    # Build metadata is only a tie-break for sorting; it is not precedence.
    a_prec, b_prec = a[:5], b[:5]
    if a_prec < b_prec:
        return -1
    if a_prec > b_prec:
        return 1
    return 0


def semver_sort(
    versions: Iterable[SemVer | str],
    *,
    reverse: bool = False,
) -> list[SemVer]:
    """Return the versions sorted by SemVer precedence, lowest first.

    The result is fully deterministic: versions with equal precedence (which
    differ only in build metadata) are ordered by their build identifiers, so
    the output does not depend on input order.  Strings are parsed and every
    element is validated before anything is sorted.  Pass ``reverse=True`` for
    highest first.

    Raises:
        TypeError: if ``versions`` is a ``str``/``bytes`` or not iterable, if an
            element is neither ``SemVer`` nor ``str``, or if ``reverse`` is not a
            ``bool``.
        ValueError: if an element is a malformed version string.
    """
    if isinstance(versions, (str, bytes, bytearray)):
        raise TypeError("versions must be an iterable of versions, not a single string")
    if type(reverse) is not bool:
        raise TypeError(f"reverse must be a bool, not {type(reverse).__name__}")
    if not isinstance(versions, Iterable):
        raise TypeError(f"versions must be iterable, not {type(versions).__name__}")
    parsed = [_as_semver(item, "version") for item in versions]
    return sorted(parsed, key=_precedence_key, reverse=reverse)
