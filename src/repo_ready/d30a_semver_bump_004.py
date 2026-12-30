"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Pure standard library. Rules:

- ``feat`` commits bump the minor version, ``fix`` commits bump the patch
  version. Any other conventional type (``docs``, ``chore``, ...) does not
  bump anything, and titles that are not conventional commits are ignored.
- A breaking change is marked with ``!`` before the colon (``feat!: ...``,
  ``refactor(api)!: ...``) or with a ``BREAKING CHANGE:`` /
  ``BREAKING-CHANGE:`` footer line in the body. Breaking changes bump the
  major version, whatever their type.
- The result of ``next_version`` does not depend on the order of the commits.
- Prerelease versions (``1.2.0-rc.1``) follow the usual rules: the release
  that finishes a prerelease keeps its core version when the bump would
  already be contained in it (``1.0.0-rc.1`` + breaking -> ``1.0.0``,
  ``1.2.0-rc.1`` + feat -> ``1.2.0``, ``1.2.3-rc.1`` + fix -> ``1.2.3``).
  Passing ``prerelease="rc"`` produces ``X.Y.Z-rc.N`` and counts ``N`` up
  from 0 while the core version stays the same.
- Build metadata (``+build``) is accepted on input and dropped from output.

Errors: a wrong argument type raises ``TypeError``; a wrong value (malformed
version, empty title, out-of-range number, ...) raises ``SemverBumpError``,
which subclasses ``ValueError``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import IntEnum

__all__ = [
    "MAX_COMPONENT",
    "BumpLevel",
    "BumpReport",
    "CommitMessage",
    "ParsedCommit",
    "SemverBumpError",
    "Version",
    "analyze_commits",
    "bump_level",
    "next_version",
    "parse_commit_title",
]

MAX_COMPONENT = 2**63 - 1
"""Largest allowed value of a major, minor or patch number."""

_IDENT_CHARS = r"[0-9A-Za-z-]"
_NUMERIC_ID = r"(?:0|[1-9][0-9]*)"
_ALPHA_ID = r"[0-9]*[A-Za-z-][0-9A-Za-z-]*"
_SEMVER_RE = re.compile(
    r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)"
    rf"(?:-((?:{_NUMERIC_ID}|{_ALPHA_ID})(?:\.(?:{_NUMERIC_ID}|{_ALPHA_ID}))*))?"
    rf"(?:\+({_IDENT_CHARS}+(?:\.{_IDENT_CHARS}+)*))?"
)
_PRERELEASE_ID_RE = re.compile(rf"(?:{_NUMERIC_ID}|{_ALPHA_ID})")
_BUILD_ID_RE = re.compile(rf"{_IDENT_CHARS}+")
_CHANNEL_RE = re.compile(rf"{_ALPHA_ID}")
_CONVENTIONAL_RE = re.compile(
    r"(?P<type>[a-z]+)(?:\((?P<scope>[^()\r\n]+)\))?(?P<bang>!)?: (?P<description>\S.*)"
)
_BREAKING_FOOTER_RE = re.compile(r"BREAKING[ -]CHANGE: \S.*")


class SemverBumpError(ValueError):
    """Raised for a value that is not valid input (malformed or out of range)."""


class BumpLevel(IntEnum):
    """Version component that a set of commits requires, ordered by weight."""

    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


def _check_str(name: str, value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be str, not {type(value).__name__}")
    return value


def _check_component(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be int, not {type(value).__name__}")
    if not 0 <= value <= MAX_COMPONENT:
        raise SemverBumpError(f"{name} must be between 0 and {MAX_COMPONENT}, got {value}")
    return value


@dataclass(frozen=True)
class Version:
    """A SemVer 2.0.0 version with validated components."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _check_component("major", self.major)
        _check_component("minor", self.minor)
        _check_component("patch", self.patch)
        for name, value, pattern in (
            ("prerelease", self.prerelease, _PRERELEASE_ID_RE),
            ("build", self.build, _BUILD_ID_RE),
        ):
            if not isinstance(value, tuple):
                raise TypeError(f"{name} must be tuple, not {type(value).__name__}")
            for ident in value:
                _check_str(f"{name} identifier", ident)
                if pattern.fullmatch(ident) is None:
                    raise SemverBumpError(f"invalid {name} identifier: {ident!r}")

    @classmethod
    def parse(cls, text: object) -> Version:
        """Parse ``MAJOR.MINOR.PATCH[-PRERELEASE][+BUILD]`` strictly."""
        _check_str("version", text)
        match = _SEMVER_RE.fullmatch(text)
        if match is None:
            raise SemverBumpError(f"not a SemVer 2.0.0 version: {text!r}")
        major, minor, patch = (_component(part) for part in match.group(1, 2, 3))
        pre = tuple(match.group(4).split(".")) if match.group(4) else ()
        build = tuple(match.group(5).split(".")) if match.group(5) else ()
        return cls(major, minor, patch, pre, build)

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


def _component(digits: str) -> int:
    if len(digits) > len(str(MAX_COMPONENT)):
        raise SemverBumpError(f"version component too large: {digits[:20]}...")
    value = int(digits)
    if value > MAX_COMPONENT:
        raise SemverBumpError(f"version component too large: {value}")
    return value


@dataclass(frozen=True)
class CommitMessage:
    """A commit title and optional body, validated on creation."""

    title: str
    body: str = ""

    def __post_init__(self) -> None:
        _check_title(self.title)
        _check_str("body", self.body)


@dataclass(frozen=True)
class ParsedCommit:
    """Result of parsing one commit title."""

    title: str
    type: str | None
    scope: str | None
    description: str | None
    breaking: bool
    level: BumpLevel


@dataclass(frozen=True)
class BumpReport:
    """Summary of a set of commits. All tuples are sorted by title."""

    level: BumpLevel
    breaking: tuple[str, ...] = field(default=())
    features: tuple[str, ...] = field(default=())
    fixes: tuple[str, ...] = field(default=())
    ignored: tuple[str, ...] = field(default=())


def _check_title(title: object) -> str:
    _check_str("title", title)
    if not title.strip():
        raise SemverBumpError("commit title must not be empty")
    if "\n" in title or "\r" in title:
        raise SemverBumpError("commit title must be a single line")
    if title != title.strip():
        raise SemverBumpError("commit title must not have leading or trailing whitespace")
    return title


def parse_commit_title(title: str, body: str = "") -> ParsedCommit:
    """Parse a conventional commit title (and optional body) into a ``ParsedCommit``."""
    _check_title(title)
    _check_str("body", body)
    match = _CONVENTIONAL_RE.fullmatch(title)
    if match is None:
        return ParsedCommit(title, None, None, None, False, BumpLevel.NONE)
    commit_type = match.group("type")
    breaking = match.group("bang") is not None or any(
        _BREAKING_FOOTER_RE.fullmatch(line) for line in body.splitlines()
    )
    if breaking:
        level = BumpLevel.MAJOR
    elif commit_type == "feat":
        level = BumpLevel.MINOR
    elif commit_type == "fix":
        level = BumpLevel.PATCH
    else:
        level = BumpLevel.NONE
    return ParsedCommit(
        title,
        commit_type,
        match.group("scope"),
        match.group("description"),
        breaking,
        level,
    )


def _normalize_commits(commits: object) -> list[ParsedCommit]:
    if isinstance(commits, (str, bytes, CommitMessage, ParsedCommit)) or not isinstance(
        commits, Iterable
    ):
        raise TypeError(f"commits must be an iterable of commits, not {type(commits).__name__}")
    parsed: list[ParsedCommit] = []
    for item in commits:
        if isinstance(item, CommitMessage):
            parsed.append(parse_commit_title(item.title, item.body))
        elif isinstance(item, str):
            parsed.append(parse_commit_title(item))
        else:
            raise TypeError(f"commit must be str or CommitMessage, not {type(item).__name__}")
    return parsed


def analyze_commits(commits: Iterable[CommitMessage | str]) -> BumpReport:
    """Summarize commits: the required bump level and sorted title lists."""
    parsed = _normalize_commits(commits)
    level = max((p.level for p in parsed), default=BumpLevel.NONE)
    return BumpReport(
        level=level,
        breaking=tuple(sorted(p.title for p in parsed if p.breaking)),
        features=tuple(sorted(p.title for p in parsed if p.level is BumpLevel.MINOR)),
        fixes=tuple(sorted(p.title for p in parsed if p.level is BumpLevel.PATCH)),
        ignored=tuple(sorted(p.title for p in parsed if p.level is BumpLevel.NONE)),
    )


def bump_level(commits: Iterable[CommitMessage | str]) -> BumpLevel:
    """Return the highest bump level required by ``commits`` (order-independent)."""
    return analyze_commits(commits).level


def _bump_core(version: Version, level: BumpLevel) -> tuple[int, int, int]:
    """Core version after applying ``level``, honouring a pending prerelease."""
    major, minor, patch = version.core
    pending = bool(version.prerelease)
    if level is BumpLevel.MAJOR:
        if pending and minor == 0 and patch == 0:
            return (major, minor, patch)
        return (major + 1, 0, 0)
    if level is BumpLevel.MINOR:
        if pending and patch == 0:
            return (major, minor, patch)
        return (major, minor + 1, 0)
    if pending:
        return (major, minor, patch)
    return (major, minor, patch + 1)


def _check_result(core: tuple[int, int, int]) -> tuple[int, int, int]:
    for name, value in zip(("major", "minor", "patch"), core):
        if value > MAX_COMPONENT:
            raise SemverBumpError(f"next {name} version exceeds {MAX_COMPONENT}")
    return core


def next_version(
    current: str | Version,
    commits: Iterable[CommitMessage | str],
    *,
    prerelease: str | None = None,
) -> str | None:
    """Return the next version string, or ``None`` when no commit requires a bump.

    ``prerelease`` is an optional channel identifier such as ``"rc"``; when it
    is given the result is a prerelease ``X.Y.Z-<channel>.N``.
    """
    if isinstance(current, Version):
        version = current
    else:
        version = Version.parse(current)
    if prerelease is not None:
        _check_str("prerelease", prerelease)
        if _CHANNEL_RE.fullmatch(prerelease) is None or prerelease.isdigit():
            raise SemverBumpError(f"invalid prerelease channel: {prerelease!r}")
    level = bump_level(commits)
    if level is BumpLevel.NONE:
        return None
    core = _check_result(_bump_core(version, level))

    if prerelease is None:
        return "{}.{}.{}".format(*core)

    same_core = core == version.core
    if (
        same_core
        and len(version.prerelease) == 2
        and version.prerelease[0] == prerelease
        and version.prerelease[1].isdigit()
    ):
        counter = int(version.prerelease[1]) + 1
    else:
        counter = 0
    if counter > MAX_COMPONENT:
        raise SemverBumpError("prerelease counter exceeds limit")
    return "{}.{}.{}-{}.{}".format(*core, prerelease, counter)
