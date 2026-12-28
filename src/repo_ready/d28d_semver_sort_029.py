"""Parse, compare and sort full SemVer 2.0.0 version strings (variant d28d-029).

Pure standard library. Versions follow https://semver.org/spec/v2.0.0.html:

- ``MAJOR.MINOR.PATCH`` with non-negative integers and no leading zeros.
- Optional ``-prerelease``: dot-separated identifiers of ``[0-9A-Za-z-]``;
  numeric identifiers must not have leading zeros.
- Optional ``+build``: dot-separated identifiers of ``[0-9A-Za-z-]``
  (leading zeros allowed).

Precedence ignores build metadata, as the spec requires. ``sort_versions``
breaks precedence ties by comparing build identifiers so that the result
does not depend on input order.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Union

__all__ = [
    "SemVer",
    "compare_versions",
    "parse_semver",
    "sort_versions",
]

_NUMERIC = r"0|[1-9][0-9]*"
_ALNUM = r"[0-9]*[A-Za-z-][0-9A-Za-z-]*"
_PRERELEASE_ID = rf"(?:{_NUMERIC}|{_ALNUM})"
_BUILD_ID = r"[0-9A-Za-z-]+"
_SEMVER_RE = re.compile(
    rf"(?P<major>{_NUMERIC})\.(?P<minor>{_NUMERIC})\.(?P<patch>{_NUMERIC})"
    rf"(?:-(?P<prerelease>{_PRERELEASE_ID}(?:\.{_PRERELEASE_ID})*))?"
    rf"(?:\+(?P<build>{_BUILD_ID}(?:\.{_BUILD_ID})*))?"
)

Identifier = Union[int, str]
VersionLike = Union[str, "SemVer"]


@dataclass(frozen=True)
class SemVer:
    """A parsed SemVer 2.0.0 version.

    Numeric prerelease identifiers are stored as ``int``, alphanumeric ones
    as ``str``. Build identifiers are always ``str``.
    """

    major: int
    minor: int
    patch: int
    prerelease: tuple[Identifier, ...] = ()
    build: tuple[str, ...] = ()

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(str(part) for part in self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text

    @property
    def is_prerelease(self) -> bool:
        return bool(self.prerelease)


def parse_semver(text: str) -> SemVer:
    """Parse a strict SemVer 2.0.0 string.

    Raises ``TypeError`` for non-string input and ``ValueError`` for any
    string that is not an exact SemVer 2.0.0 version (no ``v`` prefix, no
    surrounding whitespace).
    """
    if not isinstance(text, str):
        raise TypeError(f"version must be a str, got {type(text).__name__}")
    match = _SEMVER_RE.fullmatch(text)
    if match is None:
        raise ValueError(f"invalid semantic version: {text!r}")
    prerelease_text = match.group("prerelease")
    build_text = match.group("build")
    prerelease: tuple[Identifier, ...] = ()
    if prerelease_text is not None:
        prerelease = tuple(
            int(part) if part.isdigit() else part
            for part in prerelease_text.split(".")
        )
    build: tuple[str, ...] = ()
    if build_text is not None:
        build = tuple(build_text.split("."))
    return SemVer(
        major=int(match.group("major")),
        minor=int(match.group("minor")),
        patch=int(match.group("patch")),
        prerelease=prerelease,
        build=build,
    )


def _coerce(version: VersionLike) -> SemVer:
    if isinstance(version, SemVer):
        return version
    return parse_semver(version)


def _compare_identifiers(left: Identifier, right: Identifier) -> int:
    # Numeric identifiers always have lower precedence than alphanumeric ones.
    if isinstance(left, int) and isinstance(right, int):
        return (left > right) - (left < right)
    if isinstance(left, int):
        return -1
    if isinstance(right, int):
        return 1
    return (left > right) - (left < right)


def _compare_prerelease(
    left: tuple[Identifier, ...], right: tuple[Identifier, ...]
) -> int:
    # A version without prerelease outranks any prerelease of the same core.
    if not left or not right:
        return (not left) - (not right)
    for left_id, right_id in zip(left, right):
        result = _compare_identifiers(left_id, right_id)
        if result:
            return result
    return (len(left) > len(right)) - (len(left) < len(right))


def compare_versions(left: VersionLike, right: VersionLike) -> int:
    """Return -1, 0 or 1 by SemVer precedence; build metadata is ignored."""
    a, b = _coerce(left), _coerce(right)
    core_a = (a.major, a.minor, a.patch)
    core_b = (b.major, b.minor, b.patch)
    if core_a != core_b:
        return (core_a > core_b) - (core_a < core_b)
    return _compare_prerelease(a.prerelease, b.prerelease)


class _SortKey:
    __slots__ = ("version",)

    def __init__(self, version: SemVer) -> None:
        self.version = version

    def __lt__(self, other: _SortKey) -> bool:
        result = compare_versions(self.version, other.version)
        if result:
            return result < 0
        # Equal precedence: order by build metadata for a deterministic result.
        return self.version.build < other.version.build


def sort_versions(
    versions: Iterable[VersionLike], *, reverse: bool = False
) -> list[SemVer]:
    """Parse and sort versions by SemVer precedence.

    Raises ``TypeError`` if ``versions`` is a bare string, and re-raises
    parse errors with the offending item's index. An empty iterable yields
    an empty list.
    """
    if isinstance(versions, (str, bytes)):
        raise TypeError("versions must be an iterable of versions, not a string")
    parsed: list[SemVer] = []
    for index, item in enumerate(versions):
        try:
            parsed.append(_coerce(item))
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"item {index}: {exc}") from exc
    return sorted(parsed, key=_SortKey, reverse=reverse)
