"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Public API:

- :class:`Version` - an immutable, validated ``MAJOR.MINOR.PATCH[-pre]``
  version with SemVer 2.0.0 precedence ordering.
- :class:`Commit` - a commit record (title plus optional body).
- :class:`ParsedCommit` / :func:`parse_commit` - a conventional commit parsed
  into its type, scope, description, breaking flag and bump level.
- :class:`BumpLevel` / :func:`bump_level` - the release level implied by a
  collection of commits.
- :func:`next_version` - the next version for a current version and commits.

Rules:

- ``feat`` raises the minor version, ``fix`` and ``perf`` raise the patch
  version; other conventional types do not trigger a release on their own.
- A breaking change (``type!:`` or a ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:``
  body footer) raises the major version, whatever the type.
- When several commits are given the highest level wins, so the result does
  not depend on commit order.
- Bumping a major or minor version resets the lower components to zero.
- A pre-release current version (``2.0.0-rc.1``) is a pending release of its
  core version: the core is only raised when the bump is needed beyond what
  the pending release already covers (for example ``2.0.0-rc.1`` with a
  breaking change stays at ``2.0.0``), and a release without a new
  pre-release identifier finalizes it (``2.0.0-rc.1`` becomes ``2.0.0``).
- With ``prerelease="rc"`` the result is ``rc.1`` on the next core version, or
  the counter is incremented when the core version does not change and the
  current pre-release already uses the same identifier.
- If there are no releasable commits and no pre-release is requested, the
  current version is returned unchanged.

Build metadata (``+build``) in an input version is accepted and dropped, since
it does not affect precedence and is not part of the computed result.  No
``v`` prefix is accepted.

Only the standard library is used.
"""

from __future__ import annotations

import enum
import functools
import re
from collections.abc import Iterable
from dataclasses import dataclass, field

__all__ = [
    "BumpLevel",
    "Commit",
    "ParsedCommit",
    "SemverBumpError",
    "Version",
    "bump_level",
    "next_version",
    "parse_commit",
    "parse_version",
]


class SemverBumpError(ValueError):
    """Raised when a version, commit, or argument is malformed."""


class BumpLevel(enum.IntEnum):
    """Release level implied by commits, ordered from least to most significant."""

    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


_IDENTIFIER_PATTERN = r"(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_VERSION_RE = re.compile(
    r"(?P<major>0|[1-9][0-9]*)\.(?P<minor>0|[1-9][0-9]*)\.(?P<patch>0|[1-9][0-9]*)"
    r"(?:-(?P<pre>" + _IDENTIFIER_PATTERN + r"(?:\." + _IDENTIFIER_PATTERN + r")*))?"
    r"(?:\+(?P<build>[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?"
)
_IDENTIFIER_RE = re.compile(_IDENTIFIER_PATTERN)
_NUMERIC_RE = re.compile(r"[0-9]+")
# A pre-release label supplied by the caller: one non-numeric identifier.
_LABEL_RE = re.compile(r"[A-Za-z-][0-9A-Za-z-]*")
_TITLE_RE = re.compile(
    r"(?P<type>[A-Za-z]+)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?"
    r": (?P<description>[^\r\n]*\S)"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ", re.MULTILINE)

_LEVEL_BY_TYPE: dict[str, BumpLevel] = {
    "feat": BumpLevel.MINOR,
    "fix": BumpLevel.PATCH,
    "perf": BumpLevel.PATCH,
}


def _check_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    if value < 0:
        raise SemverBumpError(f"{name} must be non-negative, got {value}")
    return value


@functools.total_ordering
@dataclass(frozen=True)
class Version:
    """An immutable SemVer 2.0.0 version (build metadata is not stored).

    ``prerelease`` is a tuple of identifier strings; an empty tuple is a
    final release.  Ordering follows SemVer 2.0.0 precedence.
    """

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = field(default=())

    def __post_init__(self) -> None:
        _check_int("major", self.major)
        _check_int("minor", self.minor)
        _check_int("patch", self.patch)
        if not isinstance(self.prerelease, tuple):
            raise TypeError(
                f"prerelease must be a tuple of str, not {type(self.prerelease).__name__}"
            )
        for identifier in self.prerelease:
            if not isinstance(identifier, str):
                raise TypeError(
                    f"prerelease identifiers must be str, not {type(identifier).__name__}"
                )
            if _IDENTIFIER_RE.fullmatch(identifier) is None:
                raise SemverBumpError(f"invalid pre-release identifier: {identifier!r}")

    def __str__(self) -> str:
        core = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            return f"{core}-{'.'.join(self.prerelease)}"
        return core

    def _precedence_key(self) -> tuple[int, int, int, int, tuple[tuple[int, int, str], ...]]:
        if not self.prerelease:
            return (self.major, self.minor, self.patch, 1, ())
        ids = tuple(
            (0, int(identifier), "") if _NUMERIC_RE.fullmatch(identifier) else (1, 0, identifier)
            for identifier in self.prerelease
        )
        return (self.major, self.minor, self.patch, 0, ids)

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._precedence_key() < other._precedence_key()


@dataclass(frozen=True)
class Commit:
    """A commit record: a title line and an optional body."""

    title: str
    body: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.title, str):
            raise TypeError(f"title must be str, not {type(self.title).__name__}")
        if not isinstance(self.body, str):
            raise TypeError(f"body must be str, not {type(self.body).__name__}")
        if "\n" in self.title or "\r" in self.title:
            raise SemverBumpError("commit title must be a single line")


@dataclass(frozen=True)
class ParsedCommit:
    """A conventional commit broken into its parts."""

    type: str
    scope: str | None
    description: str
    breaking: bool
    level: BumpLevel


def parse_version(text: object) -> Version:
    """Parse ``MAJOR.MINOR.PATCH[-prerelease][+build]`` into a :class:`Version`."""
    if not isinstance(text, str):
        raise TypeError(f"version must be str, not {type(text).__name__}")
    match = _VERSION_RE.fullmatch(text)
    if match is None:
        raise SemverBumpError(f"not a SemVer 2.0.0 version: {text!r}")
    pre = match.group("pre")
    return Version(
        int(match.group("major")),
        int(match.group("minor")),
        int(match.group("patch")),
        tuple(pre.split(".")) if pre is not None else (),
    )


def parse_commit(value: object) -> ParsedCommit:
    """Parse a conventional commit given as a :class:`Commit` or a ``str``.

    A ``str`` is split at its first newline into title and body.
    """
    if isinstance(value, str):
        title, _, body = value.partition("\n")
        commit = Commit(title, body)
    elif isinstance(value, Commit):
        commit = value
    else:
        raise TypeError(f"commit must be str or Commit, not {type(value).__name__}")

    match = _TITLE_RE.fullmatch(commit.title)
    if match is None:
        raise SemverBumpError(f"malformed conventional commit title: {commit.title!r}")

    commit_type = match.group("type").lower()
    breaking = match.group("bang") is not None or _BREAKING_FOOTER_RE.search(commit.body) is not None
    if breaking:
        level = BumpLevel.MAJOR
    else:
        level = _LEVEL_BY_TYPE.get(commit_type, BumpLevel.NONE)
    return ParsedCommit(
        type=commit_type,
        scope=match.group("scope"),
        description=match.group("description"),
        breaking=breaking,
        level=level,
    )


def _as_commit_list(commits: object) -> tuple[ParsedCommit, ...]:
    if commits is None or isinstance(commits, (str, bytes, bytearray, Commit)):
        raise TypeError("commits must be an iterable of str or Commit")
    if not isinstance(commits, Iterable):
        raise TypeError(f"commits must be an iterable, not {type(commits).__name__}")
    return tuple(parse_commit(item) for item in commits)


def bump_level(commits: Iterable[str | Commit]) -> BumpLevel:
    """Return the highest :class:`BumpLevel` implied by ``commits``.

    An empty collection yields :attr:`BumpLevel.NONE`.
    """
    parsed = _as_commit_list(commits)
    return max((item.level for item in parsed), default=BumpLevel.NONE)


def _bumped_core(core: tuple[int, int, int], level: BumpLevel) -> tuple[int, int, int]:
    major, minor, patch = core
    if level is BumpLevel.MAJOR:
        return (major + 1, 0, 0)
    if level is BumpLevel.MINOR:
        return (major, minor + 1, 0)
    return (major, minor, patch + 1)


def _pending_core(cur: Version, level: BumpLevel) -> tuple[int, int, int] | None:
    """Core for a pre-release ``cur``; ``None`` if the core is unchanged."""
    core = (cur.major, cur.minor, cur.patch)
    if level is BumpLevel.MAJOR and (cur.minor, cur.patch) != (0, 0):
        return _bumped_core(core, level)
    if level is BumpLevel.MINOR and cur.patch != 0:
        return _bumped_core(core, level)
    return None


def next_version(
    current: str | Version,
    commits: Iterable[str | Commit],
    *,
    prerelease: str | None = None,
) -> Version:
    """Return the next version after ``current`` for the given ``commits``.

    Args:
        current: the current version, as a :class:`Version` or SemVer string.
        commits: conventional commits, as :class:`Commit` or ``str`` values.
        prerelease: optional pre-release label such as ``"rc"`` or ``"alpha"``.

    Raises:
        TypeError: for arguments of the wrong type.
        SemverBumpError: for malformed versions, commits or labels, or when a
            pre-release is requested for a final version with no releasable
            commits.
    """
    if isinstance(current, Version):
        cur = current
    else:
        cur = parse_version(current)
    parsed = _as_commit_list(commits)
    level = max((item.level for item in parsed), default=BumpLevel.NONE)

    if prerelease is not None:
        if not isinstance(prerelease, str):
            raise TypeError(f"prerelease must be str, not {type(prerelease).__name__}")
        if _LABEL_RE.fullmatch(prerelease) is None:
            raise SemverBumpError(f"invalid pre-release label: {prerelease!r}")

    if cur.prerelease:
        raised = _pending_core(cur, level)
        core = raised if raised is not None else (cur.major, cur.minor, cur.patch)
        core_changed = raised is not None
    else:
        if level is BumpLevel.NONE:
            if prerelease is None:
                return cur
            raise SemverBumpError("no releasable commits; cannot start a pre-release")
        core = _bumped_core((cur.major, cur.minor, cur.patch), level)
        core_changed = True

    if prerelease is None:
        return Version(*core)

    if (
        not core_changed
        and len(cur.prerelease) == 2
        and cur.prerelease[0] == prerelease
        and _NUMERIC_RE.fullmatch(cur.prerelease[1]) is not None
    ):
        return Version(*core, (prerelease, str(int(cur.prerelease[1]) + 1)))
    return Version(*core, (prerelease, "1"))
