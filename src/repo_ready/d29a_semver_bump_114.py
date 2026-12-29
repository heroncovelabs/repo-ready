"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Pure standard library (variant d29a-114).

Commit classification (Conventional Commits):

- ``type!:`` or a ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footer in the
  body is a breaking change -> ``major``.
- ``feat`` -> ``minor``.
- ``fix`` and ``perf`` -> ``patch``.
- Any other well-formed conventional type (``docs``, ``chore``, ...) and any
  title that is not a conventional commit -> no release (ignored).

Version rules:

- Bumping ``major`` resets minor and patch; ``minor`` resets patch.
- A release from a prerelease (``1.2.0-rc.1``) graduates to its core version
  without a further bump when the requested level is not above the level
  implied by the prerelease core (``1.2.0`` implies ``minor``; ``1.0.0``
  implies ``major``; ``1.2.3`` implies ``patch``).
- ``prerelease`` (an identifier such as ``"rc"``) produces ``<core>-<id>.0``;
  repeating the same identifier on the same core increments its number.
- With no releasable commit and no prerelease change, the current version is
  returned unchanged.

Public API: ``Commit``, ``Version``, ``BumpResult``, ``parse_version``,
``parse_commit``, ``analyze_commits``, ``bump_version``, ``next_version``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Optional, Union

__all__ = [
    "BumpResult",
    "Commit",
    "Version",
    "analyze_commits",
    "bump_version",
    "next_version",
    "parse_commit",
    "parse_version",
]

LEVELS: tuple[str, ...] = ("major", "minor", "patch")
_RANK = {"patch": 1, "minor": 2, "major": 3}

_IDENT_RE = re.compile(r"[0-9A-Za-z-]+\Z")
_NUMERIC_RE = re.compile(r"(0|[1-9][0-9]*)\Z")
_VERSION_RE = re.compile(
    r"v?(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)"
    r"(?:-([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?"
    r"(?:\+([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?\Z"
)
_TITLE_RE = re.compile(
    r"(?P<type>[A-Za-z]+)(?:\((?P<scope>[^()\r\n]*)\))?(?P<bang>!)?: (?P<desc>[^\r\n]*\S)\Z"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ", re.MULTILINE)
_MAX_TITLE_LENGTH = 10_000


def _check_int(name: str, value: object) -> int:
    if type(value) is not int:  # rejects bool and int subclasses
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    return value


def _check_identifiers(name: str, identifiers: tuple[str, ...]) -> None:
    for ident in identifiers:
        if not _IDENT_RE.fullmatch(ident):
            raise ValueError(f"{name} has invalid identifier {ident!r}")
        if ident.isdigit() and not _NUMERIC_RE.fullmatch(ident):
            raise ValueError(f"{name} has numeric identifier with leading zero: {ident!r}")


@dataclass(frozen=True)
class Version:
    """A SemVer 2.0.0 version. ``prerelease`` and ``build`` are identifier tuples."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _check_int("major", self.major)
        _check_int("minor", self.minor)
        _check_int("patch", self.patch)
        if type(self.prerelease) is not tuple:
            raise TypeError("prerelease must be a tuple of str")
        if type(self.build) is not tuple:
            raise TypeError("build must be a tuple of str")
        for ident in self.prerelease + self.build:
            if type(ident) is not str:
                raise TypeError("prerelease and build identifiers must be str")
        _check_identifiers("prerelease", self.prerelease)
        _check_identifiers("build", self.build)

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


@dataclass(frozen=True)
class Commit:
    """A commit record: its title (first line) and optional body."""

    title: str
    body: str = ""

    def __post_init__(self) -> None:
        if type(self.title) is not str:
            raise TypeError(f"title must be a str, not {type(self.title).__name__}")
        if type(self.body) is not str:
            raise TypeError(f"body must be a str, not {type(self.body).__name__}")
        if not self.title.strip():
            raise ValueError("title must not be empty")
        if len(self.title) > _MAX_TITLE_LENGTH:
            raise ValueError("title is too long")


@dataclass(frozen=True)
class ParsedCommit:
    """A conventional commit classified for versioning."""

    type: str
    scope: Optional[str]
    description: str
    breaking: bool
    level: Optional[str]  # "major", "minor", "patch" or None (no release)


@dataclass(frozen=True)
class BumpResult:
    """Summary of a commit list: the highest level and per-level counts."""

    level: Optional[str]
    major_count: int
    minor_count: int
    patch_count: int
    ignored_count: int


def parse_version(text: object) -> Version:
    """Parse ``[v]MAJOR.MINOR.PATCH[-pre][+build]`` strictly."""
    if type(text) is not str:
        raise TypeError(f"version must be a str, not {type(text).__name__}")
    match = _VERSION_RE.fullmatch(text)
    if match is None:
        raise ValueError(f"not a valid SemVer version: {text!r}")
    major, minor, patch = (int(part) for part in match.group(1, 2, 3))
    pre_text, build_text = match.group(4), match.group(5)
    prerelease = tuple(pre_text.split(".")) if pre_text else ()
    build = tuple(build_text.split(".")) if build_text else ()
    return Version(major, minor, patch, prerelease, build)


def parse_commit(commit: Union[Commit, str]) -> ParsedCommit:
    """Classify a commit. Non-conventional titles yield ``level=None``."""
    if isinstance(commit, str):
        commit = Commit(commit)
    elif type(commit) is not Commit:
        raise TypeError(f"commit must be a Commit or str, not {type(commit).__name__}")

    title = commit.title.strip()
    breaking_footer = bool(_BREAKING_FOOTER_RE.search(commit.body))
    match = _TITLE_RE.fullmatch(title)
    if match is None:
        return ParsedCommit("", None, title, breaking_footer, None)

    ctype = match.group("type").lower()
    scope = match.group("scope")
    breaking = breaking_footer or match.group("bang") is not None
    if breaking:
        level: Optional[str] = "major"
    elif ctype == "feat":
        level = "minor"
    elif ctype in ("fix", "perf"):
        level = "patch"
    else:
        level = None
    return ParsedCommit(ctype, scope, match.group("desc"), breaking, level)


def analyze_commits(commits: Iterable[Union[Commit, str]]) -> BumpResult:
    """Summarise the release level implied by a sequence of commits."""
    if isinstance(commits, (str, bytes)) or not isinstance(commits, Iterable):
        raise TypeError("commits must be an iterable of Commit or str, not a single string")
    counts = {"major": 0, "minor": 0, "patch": 0}
    ignored = 0
    for commit in commits:
        level = parse_commit(commit).level
        if level is None:
            ignored += 1
        else:
            counts[level] += 1
    highest = next((lvl for lvl in LEVELS if counts[lvl]), None)
    return BumpResult(highest, counts["major"], counts["minor"], counts["patch"], ignored)


def _check_level(level: object) -> Optional[str]:
    if level is None:
        return None
    if type(level) is not str:
        raise TypeError(f"level must be a str or None, not {type(level).__name__}")
    if level not in _RANK:
        raise ValueError(f"level must be one of {LEVELS}, got {level!r}")
    return level


def _check_prerelease(prerelease: object) -> Optional[str]:
    if prerelease is None:
        return None
    if type(prerelease) is not str:
        raise TypeError(f"prerelease must be a str or None, not {type(prerelease).__name__}")
    if not _IDENT_RE.fullmatch(prerelease) or prerelease.isdigit():
        raise ValueError(f"prerelease must be an alphanumeric identifier, got {prerelease!r}")
    return prerelease


def _bump_core(core: tuple[int, int, int], level: str) -> tuple[int, int, int]:
    major, minor, patch = core
    if level == "major":
        return (major + 1, 0, 0)
    if level == "minor":
        return (major, minor + 1, 0)
    return (major, minor, patch + 1)


def _implied_level(core: tuple[int, int, int]) -> str:
    _, minor, patch = core
    if patch:
        return "patch"
    if minor:
        return "minor"
    return "major"


def bump_version(
    current: Union[Version, str],
    level: Optional[str],
    prerelease: Optional[str] = None,
) -> Version:
    """Return the version after applying ``level`` (``None`` = no core bump).

    See the module docstring for prerelease and graduation rules.
    """
    if type(current) is str:
        current = parse_version(current)
    elif type(current) is not Version:
        raise TypeError(f"current must be a Version or str, not {type(current).__name__}")
    level = _check_level(level)
    prerelease = _check_prerelease(prerelease)

    base = current.core
    if current.prerelease:
        # A prerelease graduates to its core unless a higher level is requested.
        target = base
        if level is not None and _RANK[level] > _RANK[_implied_level(base)]:
            target = _bump_core(base, level)
        if target == base and prerelease is None:
            return Version(*base, (), current.build)
        if target == base and prerelease is not None and prerelease == current.prerelease[0]:
            # Same identifier on the same core: advance the counter (never lower).
            number = int(current.prerelease[1]) + 1 if _is_counter(current.prerelease) else 1
            return Version(*base, (prerelease, str(number)), current.build)
        if prerelease is None:
            return Version(*target, (), current.build)
        return Version(*target, (prerelease, "0"), current.build)

    if level is None:
        # Nothing releasable: keep the version unchanged.
        return current
    target = _bump_core(base, level)
    if prerelease is None:
        return Version(*target, (), current.build)
    return Version(*target, (prerelease, "0"), current.build)


def _is_counter(pre: tuple[str, ...]) -> bool:
    return len(pre) == 2 and pre[1].isdigit() and bool(_NUMERIC_RE.fullmatch(pre[1]))


def next_version(
    current: Union[Version, str],
    commits: Iterable[Union[Commit, str]],
    prerelease: Optional[str] = None,
) -> Version:
    """Compute the next version from ``current`` and a list of commits."""
    result = analyze_commits(commits)
    return bump_version(current, result.level, prerelease)
