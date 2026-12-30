"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Public API
----------
``next_version(current, titles, *, prerelease=None, strict=True)``
    Parse ``current`` as a SemVer 2.0.0 version, classify every commit title
    and return a :class:`BumpResult` with the next version.

``parse_version(text)`` / ``parse_commit_title(title)`` / ``determine_bump(commits)``
    The building blocks used by :func:`next_version`, usable on their own.

Bump rules
----------
- ``type!:`` or ``type(scope)!:`` (a breaking change) -> MAJOR.
- ``feat`` -> MINOR.
- ``fix`` and ``perf`` -> PATCH.
- any other well-formed type (``docs``, ``chore``, ...) -> NONE.
- The highest level over all titles wins; no titles means NONE.

Pre-release rules
-----------------
When ``current`` is a pre-release, the pending release may already be
represented by its core version, e.g. ``2.0.0-rc.1`` followed by a ``fix``
releases ``2.0.0``.  The core is therefore kept when the bump level only
touches fields that are already zero (MAJOR with minor and patch 0, MINOR
with patch 0) or the patch field itself (PATCH); otherwise the core is
bumped normally.

- Without ``prerelease``: the result is the final core version (any
  pre-release identifiers and build metadata are dropped).
- With ``prerelease="rc"``: the result is ``<core>-rc.1``.  If ``current`` is
  already ``<core>-rc.N`` for the same core, the result is ``<core>-rc.N+1``.

NONE-level results return ``current`` without build metadata and without
any new pre-release identifier.

Build metadata never influences precedence and is always dropped from the
computed version.

Errors
------
All validation errors derive from :class:`SemverBumpError` (a
:class:`ValueError`).  A value of the wrong Python type raises
:class:`TypeError` before any parsing happens.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

__all__ = [
    "BumpLevel",
    "BumpResult",
    "ConventionalCommit",
    "InvalidCommitTitleError",
    "InvalidVersionError",
    "SemverBumpError",
    "Version",
    "determine_bump",
    "next_version",
    "parse_commit_title",
    "parse_version",
]


class SemverBumpError(ValueError):
    """Base class for invalid versions, titles or pre-release tags."""


class InvalidVersionError(SemverBumpError):
    """Raised when a version string is not valid SemVer 2.0.0."""


class InvalidCommitTitleError(SemverBumpError):
    """Raised when a commit title is not a well-formed conventional commit."""


class BumpLevel(str, Enum):
    """Release level implied by a set of commits, ordered NONE < PATCH < MINOR < MAJOR."""

    NONE = "none"
    PATCH = "patch"
    MINOR = "minor"
    MAJOR = "major"

    @property
    def rank(self) -> int:
        return _LEVEL_RANK[self]


_LEVEL_RANK = {
    BumpLevel.NONE: 0,
    BumpLevel.PATCH: 1,
    BumpLevel.MINOR: 2,
    BumpLevel.MAJOR: 3,
}

_TYPE_LEVELS = {
    "feat": BumpLevel.MINOR,
    "fix": BumpLevel.PATCH,
    "perf": BumpLevel.PATCH,
}

_NUMERIC_ID = r"0|[1-9][0-9]*"
_ALNUM_ID = r"[0-9]*[A-Za-z-][0-9A-Za-z-]*"
_PRERELEASE_ID = rf"(?:{_NUMERIC_ID}|{_ALNUM_ID})"
_SEMVER_RE = re.compile(
    rf"(?P<major>0|[1-9][0-9]*)\.(?P<minor>0|[1-9][0-9]*)\.(?P<patch>0|[1-9][0-9]*)"
    rf"(?:-(?P<prerelease>{_PRERELEASE_ID}(?:\.{_PRERELEASE_ID})*))?"
    r"(?:\+(?P<build>[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?"
)
_PRERELEASE_TAG_RE = re.compile(rf"{_PRERELEASE_ID}")
_TITLE_RE = re.compile(
    r"(?P<type>[A-Za-z][A-Za-z-]*)"
    r"(?:\((?P<scope>\S(?:[^()]*\S)?)\))?"
    r"(?P<bang>!)?"
    r": (?P<description>\S(?:.*\S)?)"
)


@dataclass(frozen=True, slots=True)
class Version:
    """A parsed SemVer 2.0.0 version.

    ``prerelease`` holds the dot-separated pre-release identifiers as strings
    (empty for a final release); ``build`` holds the build metadata identifiers.
    """

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    @property
    def core(self) -> tuple[int, int, int]:
        return (self.major, self.minor, self.patch)

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text


@dataclass(frozen=True, slots=True)
class ConventionalCommit:
    """A parsed conventional commit title."""

    title: str
    type: str
    scope: str | None
    description: str
    breaking: bool

    @property
    def level(self) -> BumpLevel:
        if self.breaking:
            return BumpLevel.MAJOR
        return _TYPE_LEVELS.get(self.type, BumpLevel.NONE)


@dataclass(frozen=True, slots=True)
class BumpResult:
    """Outcome of :func:`next_version`.

    ``commits`` holds the parsed well-formed titles in input order.
    ``ignored`` holds the malformed titles skipped in non-strict mode, in input order.
    """

    current: str
    next_version: str
    level: BumpLevel
    commits: tuple[ConventionalCommit, ...]
    ignored: tuple[str, ...]


def _check_text(value: object, what: str) -> str:
    if type(value) is not str:
        raise TypeError(f"{what} must be a str, not {type(value).__name__}")
    return value


def _has_control_chars(text: str) -> bool:
    return any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in text)


def parse_version(text: str) -> Version:
    """Parse a strict SemVer 2.0.0 version string (no leading ``v``, no spaces)."""
    _check_text(text, "version")
    match = _SEMVER_RE.fullmatch(text)
    if match is None:
        raise InvalidVersionError(f"not a valid SemVer 2.0.0 version: {text!r}")
    prerelease = match.group("prerelease")
    build = match.group("build")
    try:
        numbers = (int(match.group("major")), int(match.group("minor")), int(match.group("patch")))
    except ValueError as exc:  # Python's int-digit limit
        raise InvalidVersionError(f"version component too large: {text!r}") from exc
    return Version(
        major=numbers[0],
        minor=numbers[1],
        patch=numbers[2],
        prerelease=tuple(prerelease.split(".")) if prerelease else (),
        build=tuple(build.split(".")) if build else (),
    )


def parse_commit_title(title: str) -> ConventionalCommit:
    """Parse one conventional commit title such as ``feat(api)!: drop v1``."""
    _check_text(title, "commit title")
    if _has_control_chars(title):
        raise InvalidCommitTitleError(f"commit title contains control characters: {title!r}")
    match = _TITLE_RE.fullmatch(title)
    if match is None:
        raise InvalidCommitTitleError(f"not a conventional commit title: {title!r}")
    return ConventionalCommit(
        title=title,
        type=match.group("type").lower(),
        scope=match.group("scope"),
        description=match.group("description"),
        breaking=match.group("bang") is not None,
    )


def determine_bump(commits: Sequence[ConventionalCommit]) -> BumpLevel:
    """Return the highest bump level implied by ``commits`` (NONE when empty)."""
    if isinstance(commits, (str, bytes)) or not isinstance(commits, Sequence):
        raise TypeError("commits must be a sequence of ConventionalCommit")
    level = BumpLevel.NONE
    for commit in commits:
        if not isinstance(commit, ConventionalCommit):
            raise TypeError(
                f"commits must hold ConventionalCommit items, not {type(commit).__name__}"
            )
        if commit.level.rank > level.rank:
            level = commit.level
    return level


def _bumped_core(version: Version, level: BumpLevel) -> tuple[int, int, int]:
    major, minor, patch = version.core
    prerelease = bool(version.prerelease)
    if level is BumpLevel.MAJOR:
        if prerelease and minor == 0 and patch == 0:
            return (major, 0, 0)
        return (major + 1, 0, 0)
    if level is BumpLevel.MINOR:
        if prerelease and patch == 0:
            return (major, minor, 0)
        return (major, minor + 1, 0)
    if level is BumpLevel.PATCH:
        if prerelease:
            return (major, minor, patch)
        return (major, minor, patch + 1)
    return (major, minor, patch)


def _check_prerelease_tag(tag: object) -> str | None:
    if tag is None:
        return None
    _check_text(tag, "prerelease")
    if _PRERELEASE_TAG_RE.fullmatch(tag) is None:
        raise SemverBumpError(f"invalid prerelease identifier: {tag!r}")
    return tag


def next_version(
    current: str,
    titles: Sequence[str],
    *,
    prerelease: str | None = None,
    strict: bool = True,
) -> BumpResult:
    """Return the next SemVer version implied by ``titles``.

    ``titles`` must be a list or tuple of commit title strings.  With
    ``strict=True`` (default) a malformed title raises
    :class:`InvalidCommitTitleError`; with ``strict=False`` it is skipped and
    reported in ``BumpResult.ignored``.  ``strict`` must be a bool.
    """
    _check_text(current, "current version")
    if isinstance(titles, (str, bytes)) or not isinstance(titles, (list, tuple)):
        raise TypeError("titles must be a list or tuple of str")
    if type(strict) is not bool:
        raise TypeError("strict must be a bool")
    tag = _check_prerelease_tag(prerelease)

    version = parse_version(current)
    commits: list[ConventionalCommit] = []
    ignored: list[str] = []
    for title in titles:
        if type(title) is not str:
            raise TypeError(f"every title must be a str, not {type(title).__name__}")
        try:
            commits.append(parse_commit_title(title))
        except InvalidCommitTitleError:
            if strict:
                raise
            ignored.append(title)

    level = determine_bump(commits)
    commit_tuple = tuple(commits)
    ignored_tuple = tuple(ignored)

    if level is BumpLevel.NONE:
        plain = Version(version.major, version.minor, version.patch, version.prerelease)
        return BumpResult(current, str(plain), level, commit_tuple, ignored_tuple)

    major, minor, patch = _bumped_core(version, level)
    if tag is None:
        result = Version(major, minor, patch)
    else:
        number = 1
        if (
            version.core == (major, minor, patch)
            and len(version.prerelease) == 2
            and version.prerelease[0] == tag
            and version.prerelease[1].isdigit()
        ):
            # isdigit() is exact here: identifiers are ASCII-validated by parse_version.
            number = int(version.prerelease[1]) + 1
        result = Version(major, minor, patch, (tag, str(number)))
    try:
        rendered = str(result)
    except ValueError as exc:  # Python's int-digit limit on very large components
        raise SemverBumpError(f"next version too large to render: {current!r}") from exc
    return BumpResult(current, rendered, level, commit_tuple, ignored_tuple)
