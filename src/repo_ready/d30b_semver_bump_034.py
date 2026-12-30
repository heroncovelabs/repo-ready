"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Pure standard library (variant d30b-034). Public API:

- ``parse_version(text)`` -> ``SemVer``: strict SemVer 2.0.0 parser.
- ``parse_commit(message)`` -> ``ConventionalCommit``: parses a conventional
  commit title (``type(scope)!: description``) plus optional body footers
  (``BREAKING CHANGE: ...`` / ``BREAKING-CHANGE: ...``).
- ``plan_release(current, commits, prerelease=None)`` -> ``ReleasePlan``.
- ``next_version(current, commits, prerelease=None)`` -> ``SemVer | None``.
- ``bump_version(current, level, prerelease=None)`` -> ``SemVer``.

Bump rules
----------
- breaking change (``!`` after the type/scope, or a breaking footer) -> MAJOR
- ``feat`` -> MINOR
- ``fix`` and ``perf`` -> PATCH
- any other type (``docs``, ``chore``, ...) does not release.

The highest level among the commits wins. Lower components reset to zero.
Commit order never changes the result; ``ReleasePlan.commits`` is sorted.

Prerelease rules (``prerelease`` is an identifier such as ``"rc"``):
- from a release version, the bumped core gets ``-<prerelease>.1``;
- from ``X-<prerelease>.N`` with the same identifier, a bump that keeps the
  same core yields ``X-<prerelease>.N+1``; otherwise a new core is started;
- from a prerelease with no ``prerelease`` argument, the release graduates:
  a PATCH drops the prerelease tag, a MINOR does so when the patch is 0,
  a MAJOR does so when minor and patch are 0; otherwise the next core is used.

Build metadata is parsed and kept on ``SemVer`` but never affects bumps, and
the computed versions carry no build metadata.

``None`` means "not given" for ``prerelease``. When no commit releases, the
result is ``None`` from ``next_version``/``plan_release``.
"""

from __future__ import annotations

import enum
import re
from collections.abc import Iterable
from dataclasses import dataclass, field

__all__ = [
    "BumpLevel",
    "CommitParseError",
    "ConventionalCommit",
    "ReleasePlan",
    "SemVer",
    "VersionParseError",
    "bump_version",
    "next_version",
    "parse_commit",
    "parse_version",
    "plan_release",
]


class VersionParseError(ValueError):
    """Raised when text is not a valid SemVer 2.0.0 version."""


class CommitParseError(ValueError):
    """Raised when text is not a valid conventional commit message."""


class BumpLevel(enum.IntEnum):
    """Release level; higher values dominate."""

    PATCH = 1
    MINOR = 2
    MAJOR = 3


_NUMERIC_ID = r"0|[1-9][0-9]*"
_ALNUM_ID = r"[0-9]*[A-Za-z-][0-9A-Za-z-]*"
_PRE_ID = rf"(?:{_NUMERIC_ID}|{_ALNUM_ID})"
_BUILD_ID = r"[0-9A-Za-z-]+"

_VERSION_RE = re.compile(
    rf"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)"
    rf"(?:-({_PRE_ID}(?:\.{_PRE_ID})*))?"
    rf"(?:\+({_BUILD_ID}(?:\.{_BUILD_ID})*))?"
)
_PRE_ID_RE = re.compile(_PRE_ID)
_NUMERIC_ID_RE = re.compile(_NUMERIC_ID)
_BUILD_ID_RE = re.compile(_BUILD_ID)
_PRERELEASE_TAG_RE = re.compile(_ALNUM_ID)
_COMMIT_TITLE_RE = re.compile(
    r"([a-z]+)(?:\(([A-Za-z0-9._/-]+)\))?(!)?: ([^\s](?:.*[^\s])?)"
)
_BREAKING_FOOTER_PREFIXES = ("BREAKING CHANGE: ", "BREAKING-CHANGE: ")
_LEVEL_BY_TYPE = {"feat": BumpLevel.MINOR, "fix": BumpLevel.PATCH, "perf": BumpLevel.PATCH}


def _check_int(name: str, value: object) -> int:
    if type(value) is not int:  # bool and int subclasses are rejected
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")
    return value


def _check_identifiers(name: str, value: object, pattern: re.Pattern[str]) -> tuple[str, ...]:
    if not isinstance(value, tuple):
        raise TypeError(f"{name} must be a tuple of str, not {type(value).__name__}")
    for item in value:
        if not isinstance(item, str):
            raise TypeError(f"{name} items must be str, not {type(item).__name__}")
        if pattern.fullmatch(item) is None:
            raise ValueError(f"invalid {name} identifier: {item!r}")
    return value


@dataclass(frozen=True)
class SemVer:
    """An immutable SemVer 2.0.0 version."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = field(default=())
    build: tuple[str, ...] = field(default=())

    def __post_init__(self) -> None:
        _check_int("major", self.major)
        _check_int("minor", self.minor)
        _check_int("patch", self.patch)
        _check_identifiers("prerelease", self.prerelease, _PRE_ID_RE)
        _check_identifiers("build", self.build, _BUILD_ID_RE)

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
class ConventionalCommit:
    """A parsed conventional commit."""

    type: str
    description: str
    scope: str | None = None
    breaking: bool = False

    def __post_init__(self) -> None:
        for name in ("type", "description"):
            if not isinstance(getattr(self, name), str):
                raise TypeError(f"{name} must be a str")
        if re.fullmatch(r"[a-z]+", self.type) is None:
            raise ValueError(f"invalid commit type: {self.type!r}")
        if self.scope is not None:
            if not isinstance(self.scope, str):
                raise TypeError("scope must be a str or None")
            if re.fullmatch(r"[A-Za-z0-9._/-]+", self.scope) is None:
                raise ValueError(f"invalid commit scope: {self.scope!r}")
        if re.fullmatch(r"[^\s](?:.*[^\s])?", self.description) is None:
            raise ValueError("description must be non-empty, single-line, without outer whitespace")
        if type(self.breaking) is not bool:
            raise TypeError("breaking must be a bool")

    @property
    def level(self) -> BumpLevel | None:
        """Release level this commit requires, or ``None`` if it does not release."""
        if self.breaking:
            return BumpLevel.MAJOR
        return _LEVEL_BY_TYPE.get(self.type)


@dataclass(frozen=True)
class ReleasePlan:
    """Outcome of planning a release from commits."""

    current: SemVer
    level: BumpLevel | None
    next_version: SemVer | None
    commits: tuple[ConventionalCommit, ...]


def parse_version(text: str) -> SemVer:
    """Parse a strict SemVer 2.0.0 string such as ``1.2.3-rc.1+build.5``."""
    if not isinstance(text, str):
        raise TypeError(f"version must be a str, not {type(text).__name__}")
    match = _VERSION_RE.fullmatch(text)
    if match is None:
        raise VersionParseError(f"not a SemVer 2.0.0 version: {text!r}")
    major, minor, patch = (int(part) for part in match.group(1, 2, 3))
    prerelease = tuple(match.group(4).split(".")) if match.group(4) else ()
    build = tuple(match.group(5).split(".")) if match.group(5) else ()
    return SemVer(major, minor, patch, prerelease, build)


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a conventional commit message (title line plus optional footers)."""
    if not isinstance(message, str):
        raise TypeError(f"commit message must be a str, not {type(message).__name__}")
    lines = message.split("\n")
    title = lines[0]
    match = _COMMIT_TITLE_RE.fullmatch(title)
    if match is None:
        raise CommitParseError(f"not a conventional commit title: {title!r}")
    commit_type, scope, bang, description = match.groups()
    breaking = bang is not None or any(
        line.startswith(_BREAKING_FOOTER_PREFIXES) for line in lines[1:]
    )
    return ConventionalCommit(commit_type, description, scope, breaking)


def _coerce_version(current: object) -> SemVer:
    if isinstance(current, SemVer):
        return current
    if isinstance(current, str):
        return parse_version(current)
    raise TypeError(f"current must be a str or SemVer, not {type(current).__name__}")


def _coerce_prerelease(prerelease: object) -> str | None:
    if prerelease is None:
        return None
    if not isinstance(prerelease, str):
        raise TypeError(f"prerelease must be a str or None, not {type(prerelease).__name__}")
    if _PRERELEASE_TAG_RE.fullmatch(prerelease) is None:
        raise ValueError(f"invalid prerelease identifier: {prerelease!r}")
    return prerelease


def _coerce_level(level: object) -> BumpLevel:
    if type(level) is not BumpLevel:
        raise TypeError(f"level must be a BumpLevel, not {type(level).__name__}")
    return level


def _core_for_level(current: SemVer, level: BumpLevel) -> tuple[int, int, int]:
    major, minor, patch = current.core
    if current.prerelease:
        # Graduation rules: a prerelease already targets its own core.
        if level is BumpLevel.PATCH:
            return major, minor, patch
        if level is BumpLevel.MINOR and patch == 0:
            return major, minor, patch
        if level is BumpLevel.MAJOR and minor == 0 and patch == 0:
            return major, minor, patch
    if level is BumpLevel.MAJOR:
        return major + 1, 0, 0
    if level is BumpLevel.MINOR:
        return major, minor + 1, 0
    return major, minor, patch + 1


def bump_version(current: str | SemVer, level: BumpLevel, prerelease: str | None = None) -> SemVer:
    """Return ``current`` bumped by ``level``, optionally as a prerelease of ``prerelease``."""
    version = _coerce_version(current)
    bump = _coerce_level(level)
    tag = _coerce_prerelease(prerelease)
    core = _core_for_level(version, bump)
    if tag is None:
        return SemVer(*core)
    if (
        version.prerelease
        and version.core == core
        and len(version.prerelease) == 2
        and version.prerelease[0] == tag
        and _NUMERIC_ID_RE.fullmatch(version.prerelease[1]) is not None
    ):
        return SemVer(*core, prerelease=(tag, str(int(version.prerelease[1]) + 1)))
    return SemVer(*core, prerelease=(tag, "1"))


def _normalise_commits(commits: object) -> list[ConventionalCommit]:
    if isinstance(commits, (str, bytes, bytearray)) or not isinstance(commits, Iterable):
        raise TypeError("commits must be an iterable of str or ConventionalCommit")
    result: list[ConventionalCommit] = []
    for item in commits:
        if isinstance(item, ConventionalCommit):
            result.append(item)
        elif isinstance(item, str):
            result.append(parse_commit(item))
        else:
            raise TypeError(f"commit must be a str or ConventionalCommit, not {type(item).__name__}")
    return result


def _sort_key(commit: ConventionalCommit) -> tuple[str, str, str, bool]:
    return (commit.type, commit.scope or "", commit.description, commit.breaking)


def plan_release(
    current: str | SemVer,
    commits: Iterable[str | ConventionalCommit],
    prerelease: str | None = None,
) -> ReleasePlan:
    """Plan the release for ``commits`` applied on top of ``current``."""
    version = _coerce_version(current)
    tag = _coerce_prerelease(prerelease)
    parsed = _normalise_commits(commits)
    levels = [c.level for c in parsed if c.level is not None]
    level = max(levels) if levels else None
    next_ver = bump_version(version, level, tag) if level is not None else None
    return ReleasePlan(
        current=version,
        level=level,
        next_version=next_ver,
        commits=tuple(sorted(parsed, key=_sort_key)),
    )


def next_version(
    current: str | SemVer,
    commits: Iterable[str | ConventionalCommit],
    prerelease: str | None = None,
) -> SemVer | None:
    """Return the next version, or ``None`` when no commit releases."""
    return plan_release(current, commits, prerelease).next_version
