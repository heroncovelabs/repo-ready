"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Public API:

- :func:`parse_version` parses a strict ``MAJOR.MINOR.PATCH[-pre][+build]``
  string into a :class:`SemVer`.
- :func:`parse_commit_title` parses a Conventional Commits title (and an
  optional body, for ``BREAKING CHANGE:`` footers) into a
  :class:`ConventionalCommit`.
- :func:`determine_bump` maps commits to a :class:`BumpLevel`: breaking
  changes are MAJOR, ``feat`` is MINOR, ``fix``/``perf`` are PATCH, and every
  other type is NONE.
- :func:`bump_version` applies a level to a version, optionally starting or
  advancing a pre-release label (``alpha``, ``rc``, ...).
- :func:`next_version` combines the above and returns the resulting string.
- :func:`sort_versions` orders versions by SemVer precedence.

Invalid input raises :class:`TypeError` (wrong type) or :class:`ValueError`
(right type, malformed content).  Only the standard library is used.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import IntEnum
from typing import Iterable, Optional, Tuple, Union

__all__ = [
    "BumpLevel",
    "ConventionalCommit",
    "SemVer",
    "bump_version",
    "commit_bump_level",
    "determine_bump",
    "next_version",
    "parse_commit_title",
    "parse_version",
    "sort_versions",
]

_NUM = r"(?:0|[1-9][0-9]*)"
_PRE_ID = r"(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_SEMVER_RE = re.compile(
    rf"({_NUM})\.({_NUM})\.({_NUM})"
    rf"(?:-({_PRE_ID}(?:\.{_PRE_ID})*))?"
    rf"(?:\+([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?"
)
_IDENT_RE = re.compile(r"[0-9A-Za-z-]+")
_CONVENTIONAL_RE = re.compile(
    r"(?P<type>[A-Za-z]+)(?:\((?P<scope>[^()\r\n]*)\))?(?P<bang>!)?: (?P<desc>\S(?:.*\S)?)"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: \S", re.MULTILINE)


class BumpLevel(IntEnum):
    """How much a release increases the version, ordered by severity."""

    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


@dataclass(frozen=True)
class SemVer:
    """A validated SemVer 2.0.0 version."""

    major: int
    minor: int
    patch: int
    prerelease: Tuple[str, ...] = ()
    build: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("major", "minor", "patch"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an int, got {type(value).__name__}")
            if value < 0:
                raise ValueError(f"{name} must be non-negative, got {value}")
        for name in ("prerelease", "build"):
            value = getattr(self, name)
            if not isinstance(value, tuple):
                raise TypeError(f"{name} must be a tuple of str")
            for ident in value:
                if not isinstance(ident, str) or not _IDENT_RE.fullmatch(ident):
                    raise ValueError(f"invalid {name} identifier: {ident!r}")
                if name == "prerelease" and ident.isdigit() and len(ident) > 1 and ident[0] == "0":
                    raise ValueError(f"numeric prerelease identifier has leading zero: {ident!r}")

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text

    def sort_key(self) -> tuple:
        """Key implementing SemVer precedence (build metadata is ignored)."""
        if not self.prerelease:
            return (self.major, self.minor, self.patch, 1, ())
        ids = tuple(
            (0, int(ident), "") if ident.isdigit() else (1, 0, ident)
            for ident in self.prerelease
        )
        return (self.major, self.minor, self.patch, 0, ids)

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, SemVer):
            return NotImplemented
        return self.sort_key() < other.sort_key()


@dataclass(frozen=True)
class ConventionalCommit:
    """The parts of a Conventional Commits title that matter for versioning."""

    type: str
    scope: Optional[str]
    description: str
    breaking: bool


def _coerce_version(value: Union[SemVer, str]) -> SemVer:
    if isinstance(value, SemVer):
        return value
    if isinstance(value, str):
        return parse_version(value)
    raise TypeError(f"expected SemVer or str, got {type(value).__name__}")


def parse_version(text: str) -> SemVer:
    """Parse a strict SemVer 2.0.0 string such as ``1.2.3-rc.1+build.5``."""
    if not isinstance(text, str):
        raise TypeError(f"version must be a str, got {type(text).__name__}")
    match = _SEMVER_RE.fullmatch(text)
    if match is None:
        raise ValueError(f"not a valid SemVer 2.0.0 version: {text!r}")
    major, minor, patch, pre, build = match.groups()
    return SemVer(
        int(major),
        int(minor),
        int(patch),
        tuple(pre.split(".")) if pre else (),
        tuple(build.split(".")) if build else (),
    )


def parse_commit_title(title: str, body: str = "") -> ConventionalCommit:
    """Parse ``type(scope)!: description``; a ``BREAKING CHANGE:`` body footer also marks breaking."""
    if not isinstance(title, str):
        raise TypeError(f"title must be a str, got {type(title).__name__}")
    if not isinstance(body, str):
        raise TypeError(f"body must be a str, got {type(body).__name__}")
    match = _CONVENTIONAL_RE.fullmatch(title)
    if match is None:
        raise ValueError(f"not a conventional commit title: {title!r}")
    scope = match.group("scope")
    if scope is not None and not scope.strip():
        raise ValueError(f"empty scope in commit title: {title!r}")
    breaking = bool(match.group("bang")) or _BREAKING_FOOTER_RE.search(body) is not None
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope,
        description=match.group("desc"),
        breaking=breaking,
    )


def commit_bump_level(commit: ConventionalCommit) -> BumpLevel:
    """Return the bump level a single parsed commit requests."""
    if not isinstance(commit, ConventionalCommit):
        raise TypeError(f"expected ConventionalCommit, got {type(commit).__name__}")
    if commit.breaking:
        return BumpLevel.MAJOR
    if commit.type == "feat":
        return BumpLevel.MINOR
    if commit.type in ("fix", "perf"):
        return BumpLevel.PATCH
    return BumpLevel.NONE


def determine_bump(messages: Iterable[Union[str, ConventionalCommit]]) -> BumpLevel:
    """Return the highest bump level requested by ``messages`` (NONE when empty)."""
    if isinstance(messages, str):
        raise TypeError("messages must be an iterable of commit titles, not a str")
    level = BumpLevel.NONE
    for message in messages:
        if isinstance(message, ConventionalCommit):
            commit = message
        elif isinstance(message, str):
            commit = parse_commit_title(message)
        else:
            raise TypeError(f"expected str or ConventionalCommit, got {type(message).__name__}")
        level = max(level, commit_bump_level(commit))
    return level


def _bumped_core(current: SemVer, level: BumpLevel) -> Tuple[int, int, int]:
    if level is BumpLevel.MAJOR:
        return current.major + 1, 0, 0
    if level is BumpLevel.MINOR:
        return current.major, current.minor + 1, 0
    return current.major, current.minor, current.patch + 1


def bump_version(
    current: Union[SemVer, str],
    level: BumpLevel,
    *,
    prerelease: Optional[str] = None,
) -> SemVer:
    """Apply ``level`` to ``current`` and return the new version.

    Without ``prerelease`` the result is a stable release.  A pre-release
    ``current`` is promoted to its own core version when that core already
    satisfies ``level`` (``1.2.0-rc.1`` + MINOR gives ``1.2.0``).  With
    ``prerelease`` set (e.g. ``"rc"``) the result carries that label: the
    counter advances when ``current`` already uses it (``1.2.0-rc.1`` gives
    ``1.2.0-rc.2``), otherwise the core is bumped and ``.1`` is appended.
    Build metadata is dropped.
    """
    cur = _coerce_version(current)
    if not isinstance(level, BumpLevel):
        raise TypeError(f"level must be a BumpLevel, got {type(level).__name__}")
    if level is BumpLevel.NONE:
        raise ValueError("cannot bump by BumpLevel.NONE")
    if prerelease is None:
        if cur.prerelease and (
            level is BumpLevel.PATCH
            or (level is BumpLevel.MINOR and cur.patch == 0)
            or (level is BumpLevel.MAJOR and cur.minor == 0 and cur.patch == 0)
        ):
            return SemVer(cur.major, cur.minor, cur.patch)
        return SemVer(*_bumped_core(cur, level))
    if not isinstance(prerelease, str):
        raise TypeError(f"prerelease must be a str, got {type(prerelease).__name__}")
    if not _IDENT_RE.fullmatch(prerelease) or prerelease.isdigit():
        raise ValueError(f"invalid prerelease label: {prerelease!r}")
    if cur.prerelease and cur.prerelease[0] == prerelease:
        ids = list(cur.prerelease)
        if ids[-1].isdigit():
            ids[-1] = str(int(ids[-1]) + 1)
        else:
            ids.append("1")
        return SemVer(cur.major, cur.minor, cur.patch, tuple(ids))
    return SemVer(*_bumped_core(cur, level), prerelease=(prerelease, "1"))


def next_version(
    current: Union[SemVer, str],
    messages: Iterable[Union[str, ConventionalCommit]],
    *,
    prerelease: Optional[str] = None,
) -> str:
    """Return the next version string for ``current`` given commit ``messages``.

    If no message requests a release (or ``messages`` is empty) the current
    version is returned unchanged.
    """
    cur = _coerce_version(current)
    level = determine_bump(messages)
    if level is BumpLevel.NONE:
        return str(cur)
    return str(bump_version(cur, level, prerelease=prerelease))


def sort_versions(versions: Iterable[Union[SemVer, str]]) -> list:
    """Return versions sorted by ascending SemVer precedence."""
    return sorted((_coerce_version(v) for v in versions), key=SemVer.sort_key)
