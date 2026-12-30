"""Compute next SemVer 2.0.0 versions from conventional commit titles.

:func:`next_version` takes a current version (``"1.2.3"`` or :class:`Version`)
and an iterable of conventional commit titles (``"feat(api): add x"``) or
:class:`ConventionalCommit` objects, and returns the next release version.

Bump rules (highest level across all commits wins, order does not matter):

- a breaking change (``type!:`` or a ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:``
  footer in the body) bumps ``major`` and resets minor and patch;
- ``feat`` bumps ``minor`` and resets patch;
- ``fix`` and ``perf`` bump ``patch``;
- any other valid type (``chore``, ``docs``, ``ci``, ...) does not release.

If no commit is releasable, :func:`next_version` returns ``None``.

Prereleases: when ``prerelease`` is given (e.g. ``"rc"``) the result is
``X.Y.Z-rc.N``.  ``N`` starts at 1 and increments when the current version is
already a ``rc`` prerelease of the same target core.  A current prerelease is
finalised (its core kept) when the bump would not move past its core, e.g.
``1.2.3-rc.1`` + ``fix`` gives ``1.2.3`` and ``1.2.0-rc.1`` + ``feat`` gives
``1.2.0``.

Malformed versions, titles, bodies and prerelease tags raise
:class:`SemverBumpError` (a :class:`ValueError`); wrong argument types raise
:class:`TypeError`.  Only the Python standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Literal, Optional, Union

__all__ = [
    "TYPE_BUMPS",
    "BumpLevel",
    "ConventionalCommit",
    "SemverBumpError",
    "Version",
    "highest_bump",
    "next_version",
    "parse_commit",
    "parse_commits",
    "parse_version",
]

BumpLevel = Literal["major", "minor", "patch"]

TYPE_BUMPS: Mapping[str, BumpLevel] = {
    "feat": "minor",
    "fix": "patch",
    "perf": "patch",
}

_LEVEL_RANK: Mapping[str, int] = {"patch": 1, "minor": 2, "major": 3}

_PRE_ID = r"(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_VERSION_RE = re.compile(
    r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)"
    rf"(?:-({_PRE_ID}(?:\.{_PRE_ID})*))?"
    r"(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?"
)
_PRE_ID_RE = re.compile(_PRE_ID)
_TAG_RE = re.compile(r"[0-9A-Za-z-]+")
_TITLE_RE = re.compile(
    r"([A-Za-z]+)(?:\(([^()\r\n]+)\))?(!)?: (\S(?:[^\r\n]*\S)?)"
)
_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: \S", re.MULTILINE)


class SemverBumpError(ValueError):
    """Raised for malformed versions, commit titles, bodies or prerelease tags."""


@dataclass(frozen=True)
class Version:
    """A SemVer 2.0.0 version without build metadata."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("major", "minor", "patch"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise SemverBumpError(f"{name} must be a non-negative int, got {value!r}")
        if not isinstance(self.prerelease, tuple):
            raise TypeError("prerelease must be a tuple of strings")
        for identifier in self.prerelease:
            if not isinstance(identifier, str) or not _PRE_ID_RE.fullmatch(identifier):
                raise SemverBumpError(f"invalid prerelease identifier {identifier!r}")

    def core(self) -> tuple[int, int, int]:
        return (self.major, self.minor, self.patch)

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        return text


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed conventional commit title (type is lower-cased)."""

    type: str
    description: str
    scope: Optional[str] = None
    breaking: bool = False

    @property
    def bump(self) -> Optional[BumpLevel]:
        if self.breaking:
            return "major"
        return TYPE_BUMPS.get(self.type)


def _require_str(value: object, name: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be str, got {type(value).__name__}")


def parse_version(text: str) -> Version:
    """Parse ``MAJOR.MINOR.PATCH[-prerelease][+build]`` strictly.

    Build metadata is validated and then discarded.  Leading ``v``,
    whitespace and leading zeros are rejected.
    """
    _require_str(text, "version")
    match = _VERSION_RE.fullmatch(text)
    if match is None:
        raise SemverBumpError(f"invalid SemVer version {text!r}")
    prerelease = tuple(match.group(4).split(".")) if match.group(4) else ()
    return Version(int(match.group(1)), int(match.group(2)), int(match.group(3)), prerelease)


def parse_commit(title: str, body: str = "") -> ConventionalCommit:
    """Parse one conventional commit title, with optional body for footers."""
    _require_str(title, "title")
    _require_str(body, "body")
    match = _TITLE_RE.fullmatch(title)
    if match is None:
        raise SemverBumpError(f"malformed conventional commit title {title!r}")
    footer = _FOOTER_RE.search(body) is not None
    return ConventionalCommit(
        type=match.group(1).lower(),
        description=match.group(4),
        scope=match.group(2),
        breaking=match.group(3) is not None or footer,
    )


def _sort_key(commit: ConventionalCommit) -> tuple[str, str, str, bool]:
    return (commit.type, commit.scope or "", commit.description, commit.breaking)


def parse_commits(
    items: Iterable[Union[str, ConventionalCommit]],
) -> tuple[ConventionalCommit, ...]:
    """Normalise titles or commits into a tuple sorted by type, scope, description."""
    if isinstance(items, str):
        raise TypeError("commits must be an iterable of titles, not a single str")
    parsed: list[ConventionalCommit] = []
    for item in items:
        if isinstance(item, ConventionalCommit):
            parsed.append(item)
        elif isinstance(item, str):
            parsed.append(parse_commit(item))
        else:
            raise TypeError(f"commit must be str or ConventionalCommit, got {type(item).__name__}")
    return tuple(sorted(parsed, key=_sort_key))


def highest_bump(commits: Iterable[Union[str, ConventionalCommit]]) -> Optional[BumpLevel]:
    """Return the highest bump level among the commits, or ``None``."""
    best: Optional[BumpLevel] = None
    for commit in parse_commits(commits):
        level = commit.bump
        if level is not None and (best is None or _LEVEL_RANK[level] > _LEVEL_RANK[best]):
            best = level
    return best


def _validate_tag(prerelease: str) -> None:
    _require_str(prerelease, "prerelease")
    if not _TAG_RE.fullmatch(prerelease) or prerelease.isdigit():
        raise SemverBumpError(f"invalid prerelease tag {prerelease!r}")


def _finalizes(current: Version, level: BumpLevel) -> bool:
    """True if a bump of ``level`` lands on the core of the current prerelease."""
    if level == "patch":
        return True
    if level == "minor":
        return current.patch == 0
    return current.minor == 0 and current.patch == 0


def next_version(
    current: Union[str, Version],
    commits: Iterable[Union[str, ConventionalCommit]],
    *,
    prerelease: Optional[str] = None,
) -> Optional[Version]:
    """Return the next version implied by ``commits``, or ``None`` if none release.

    ``prerelease`` (a single SemVer identifier such as ``"rc"``) produces
    ``X.Y.Z-<prerelease>.N``.  Raises :class:`SemverBumpError` for malformed
    input and :class:`TypeError` for wrong argument types.
    """
    if isinstance(current, str):
        current = parse_version(current)
    elif not isinstance(current, Version):
        raise TypeError(f"current must be str or Version, got {type(current).__name__}")
    if prerelease is not None:
        _validate_tag(prerelease)

    level = highest_bump(commits)
    if level is None:
        return None

    major, minor, patch = current.core()
    if current.prerelease and _finalizes(current, level):
        core = (major, minor, patch)
    elif level == "major":
        core = (major + 1, 0, 0)
    elif level == "minor":
        core = (major, minor + 1, 0)
    else:
        core = (major, minor, patch + 1)

    if prerelease is None:
        return Version(*core)

    number = 1
    same_target = current.core() == core and len(current.prerelease) == 2
    if same_target and current.prerelease[0] == prerelease and current.prerelease[1].isdigit():
        number = int(current.prerelease[1]) + 1
    return Version(*core, (prerelease, str(number)))
