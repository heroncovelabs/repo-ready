"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Public API:

- :func:`parse_version` / :func:`format_version` convert between strings and
  :class:`SemVer` values.
- :func:`parse_commit_title` turns one Conventional Commits title into a
  :class:`ParsedCommit`.
- :func:`bump_level_for_titles` and :func:`semver_bump` compute the bump.

Bump rules (per title, the largest one wins):

- ``<type>!:`` or ``<type>(scope)!:`` -> major (breaking change);
- ``feat`` -> minor;
- ``fix`` and ``perf`` -> patch;
- any other well-formed type (``docs``, ``chore``, ...) -> no bump.

Titles that are not Conventional Commit titles are reported in
``BumpResult.ignored`` and do not affect the version.

Pre-release handling follows npm's ``semver.inc`` semantics: when the current
version is a pre-release whose base version already covers the requested bump
(``1.2.0-rc.1`` with a patch bump), the base version is released (``1.2.0``).
Passing ``prerelease_id`` (e.g. ``"rc"``) produces ``<base>-rc.1`` or, when the
current version is already ``<base>-rc.N``, ``<base>-rc.N+1``.  Build metadata
is accepted in the current version and dropped from the result.

Only the standard library is used.  Invalid arguments raise ``TypeError`` for
wrong types and ``ValueError`` for wrong values.
"""

from __future__ import annotations

import enum
import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "BumpLevel",
    "BumpResult",
    "ParsedCommit",
    "SemVer",
    "bump_level_for_titles",
    "format_version",
    "parse_commit_title",
    "parse_version",
    "semver_bump",
]

_SEMVER_RE = re.compile(
    r"(?P<major>0|[1-9][0-9]*)\.(?P<minor>0|[1-9][0-9]*)\.(?P<patch>0|[1-9][0-9]*)"
    r"(?:-(?P<prerelease>(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
    r"(?:\.(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*))*))?"
    r"(?:\+(?P<build>[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?"
)
_PRERELEASE_ID_RE = re.compile(r"[A-Za-z-][0-9A-Za-z-]*")
_COMMIT_RE = re.compile(
    r"(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<breaking>!)?: (?P<description>[^\r\n\t ][^\r\n]*)"
)
_NUMERIC_RE = re.compile(r"0|[1-9][0-9]*")

class BumpLevel(enum.IntEnum):
    """Size of a version bump; larger values dominate."""

    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


_TYPE_LEVELS = {
    "feat": BumpLevel.MINOR,
    "fix": BumpLevel.PATCH,
    "perf": BumpLevel.PATCH,
}


@dataclass(frozen=True)
class SemVer:
    """A parsed SemVer 2.0.0 version.

    ``prerelease`` holds the dot-separated identifiers (empty for a final
    release); ``build`` holds the build metadata identifiers.
    """

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("major", "minor", "patch"):
            value = getattr(self, name)
            if type(value) is not int:
                raise TypeError(f"{name} must be an int, not {type(value).__name__}")
            if value < 0:
                raise ValueError(f"{name} must be non-negative, got {value}")
        for name in ("prerelease", "build"):
            value = getattr(self, name)
            if type(value) is not tuple or not all(type(i) is str for i in value):
                raise TypeError(f"{name} must be a tuple of str")


@dataclass(frozen=True)
class ParsedCommit:
    """A well-formed Conventional Commits title.

    ``type`` is lower-cased, ``scope`` is ``None`` when absent, and
    ``breaking`` is true when the title carries the ``!`` marker.
    """

    type: str
    scope: str | None
    description: str
    breaking: bool

    @property
    def level(self) -> BumpLevel:
        """Bump implied by this commit on its own."""
        if self.breaking:
            return BumpLevel.MAJOR
        return _TYPE_LEVELS.get(self.type, BumpLevel.NONE)


@dataclass(frozen=True)
class BumpResult:
    """Outcome of :func:`semver_bump`.

    ``applied`` lists the commits that were parsed, in input order;
    ``ignored`` lists the titles that were not Conventional Commit titles, in
    input order.
    """

    version: str
    previous: str
    level: BumpLevel
    applied: tuple[ParsedCommit, ...]
    ignored: tuple[str, ...]


def _check_str(value: object, name: str) -> str:
    if type(value) is not str:
        raise TypeError(f"{name} must be a str, not {type(value).__name__}")
    return value


def parse_version(version: str) -> SemVer:
    """Parse a strict SemVer 2.0.0 string such as ``"1.2.3-rc.1+build.5"``."""
    _check_str(version, "version")
    match = _SEMVER_RE.fullmatch(version)
    if match is None:
        raise ValueError(f"not a SemVer 2.0.0 version: {version!r}")
    pre = match.group("prerelease")
    build = match.group("build")
    return SemVer(
        major=int(match.group("major")),
        minor=int(match.group("minor")),
        patch=int(match.group("patch")),
        prerelease=tuple(pre.split(".")) if pre else (),
        build=tuple(build.split(".")) if build else (),
    )


def format_version(version: SemVer) -> str:
    """Render a :class:`SemVer` as a string, including pre-release and build."""
    if type(version) is not SemVer:
        raise TypeError(f"version must be a SemVer, not {type(version).__name__}")
    text = f"{version.major}.{version.minor}.{version.patch}"
    if version.prerelease:
        text += "-" + ".".join(version.prerelease)
    if version.build:
        text += "+" + ".".join(version.build)
    return text


def parse_commit_title(title: str) -> ParsedCommit:
    """Parse ``type(scope)!: description``; raise ``ValueError`` if malformed."""
    _check_str(title, "title")
    match = _COMMIT_RE.fullmatch(title)
    if match is None:
        raise ValueError(f"not a Conventional Commit title: {title!r}")
    return ParsedCommit(
        type=match.group("type").lower(),
        scope=match.group("scope"),
        description=match.group("description"),
        breaking=match.group("breaking") is not None,
    )


def _titles_tuple(titles: object) -> tuple[str, ...]:
    if isinstance(titles, (str, bytes, bytearray)) or not isinstance(titles, Iterable):
        raise TypeError("titles must be an iterable of str, not " + type(titles).__name__)
    items = tuple(titles)
    for index, item in enumerate(items):
        if type(item) is not str:
            raise TypeError(
                f"titles[{index}] must be a str, not {type(item).__name__}"
            )
    return items


def _split_titles(titles: object) -> tuple[tuple[ParsedCommit, ...], tuple[str, ...]]:
    applied: list[ParsedCommit] = []
    ignored: list[str] = []
    for title in _titles_tuple(titles):
        try:
            applied.append(parse_commit_title(title))
        except ValueError:
            ignored.append(title)
    return tuple(applied), tuple(ignored)


def bump_level_for_titles(titles: object) -> BumpLevel:
    """Return the largest bump implied by ``titles`` (``NONE`` if empty)."""
    applied, _ = _split_titles(titles)
    return max((commit.level for commit in applied), default=BumpLevel.NONE)


def _check_prerelease_id(prerelease_id: object) -> str | None:
    if prerelease_id is None:
        return None
    _check_str(prerelease_id, "prerelease_id")
    if not _PRERELEASE_ID_RE.fullmatch(prerelease_id):
        raise ValueError(f"invalid pre-release identifier: {prerelease_id!r}")
    return prerelease_id


def _base_after_bump(
    current: SemVer, level: BumpLevel, pre_covered: bool
) -> tuple[int, int, int]:
    major, minor, patch = current.major, current.minor, current.patch
    if level is BumpLevel.MAJOR:
        if pre_covered and minor == 0 and patch == 0:
            return major, minor, patch
        return major + 1, 0, 0
    if level is BumpLevel.MINOR:
        if pre_covered and patch == 0:
            return major, minor, patch
        return major, minor + 1, 0
    if pre_covered:
        return major, minor, patch
    return major, minor, patch + 1


def _next_prerelease(current: SemVer, base: tuple[int, int, int], prerelease_id: str) -> SemVer:
    same_base = (current.major, current.minor, current.patch) == base
    ids = current.prerelease
    if same_base and len(ids) == 2 and ids[0] == prerelease_id and _NUMERIC_RE.fullmatch(ids[1]):
        return SemVer(*base, prerelease=(prerelease_id, str(int(ids[1]) + 1)))
    return SemVer(*base, prerelease=(prerelease_id, "1"))


def semver_bump(
    current: str,
    titles: object,
    *,
    prerelease_id: str | None = None,
) -> BumpResult:
    """Compute the next version from ``current`` and commit ``titles``.

    ``titles`` is any non-string iterable of str.  An empty sequence, or one
    with no bump-worthy commits, leaves the version unchanged.  ``prerelease_id``
    (optional, e.g. ``"rc"``) requests a pre-release of the next version.
    """
    _check_str(current, "current")
    pre_id = _check_prerelease_id(prerelease_id)
    version = parse_version(current)
    applied, ignored = _split_titles(titles)
    level = max((commit.level for commit in applied), default=BumpLevel.NONE)

    def result(text: str) -> BumpResult:
        return BumpResult(
            version=text,
            previous=current,
            level=level,
            applied=applied,
            ignored=ignored,
        )

    if level is BumpLevel.NONE:
        return result(format_version(SemVer(version.major, version.minor, version.patch, version.prerelease)))

    pre_active = bool(version.prerelease)
    base = _base_after_bump(version, level, pre_active)
    if pre_id is None:
        return result(format_version(SemVer(*base)))
    return result(format_version(_next_prerelease(version, base, pre_id)))
