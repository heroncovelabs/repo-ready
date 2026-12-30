"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Pure standard library (variant d30b-054). Commit titles follow the
Conventional Commits header form ``type(scope)!: description`` with a
lowercase type, a single space after the colon and no trailing whitespace:

- a ``!`` before the colon marks a breaking change and bumps MAJOR;
- ``feat`` bumps MINOR;
- ``fix`` and ``perf`` bump PATCH;
- any other well-formed type (``docs``, ``chore``, ...) does not bump.

The highest bump across all titles wins, so the result does not depend on
the order of the titles. With no releasable commit the current version is
returned unchanged.

Prerelease handling mirrors common release tooling:

- releasing a stable version from a prerelease drops the prerelease when
  its base already covers the bump (``1.2.0-rc.2`` + feat -> ``1.2.0``),
  otherwise the base is bumped (``1.2.3-rc.1`` + feat -> ``1.3.0``);
- requesting a prerelease channel (e.g. ``"rc"``) yields ``<base>-rc.1``,
  or increments the counter when the current version is already on that
  channel with the same base (``1.2.0-rc.1`` -> ``1.2.0-rc.2``).

Build metadata on the current version is ignored and never carried over.
Malformed versions, titles and channel names raise ``ValueError``; wrong
argument types raise ``TypeError``.
"""

from __future__ import annotations

import enum
import re
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "BumpLevel",
    "ConventionalCommit",
    "Version",
    "analyze_commits",
    "compare_versions",
    "next_version",
    "parse_commit_title",
    "parse_version",
]

_NUMBER = r"0|[1-9][0-9]*"
_PRERELEASE_ID = r"(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_BUILD_ID = r"[0-9A-Za-z-]+"
_VERSION_RE = re.compile(
    rf"(?P<major>{_NUMBER})\.(?P<minor>{_NUMBER})\.(?P<patch>{_NUMBER})"
    rf"(?:-(?P<prerelease>{_PRERELEASE_ID}(?:\.{_PRERELEASE_ID})*))?"
    rf"(?:\+(?P<build>{_BUILD_ID}(?:\.{_BUILD_ID})*))?"
)
# A visible character: no whitespace (including Unicode line breaks) and no
# C0/C1 control characters. Plain spaces are allowed only inside the text.
_VISIBLE = r"[^\s\x00-\x1f\x7f-\x9f]"
_TITLE_RE = re.compile(
    r"(?P<type>[a-z][a-z0-9]*(?:-[a-z0-9]+)*)"
    r"(?:\((?P<scope>[A-Za-z0-9][A-Za-z0-9._/-]*)\))?"
    r"(?P<breaking>!)?"
    rf": (?P<description>{_VISIBLE}(?:(?:{_VISIBLE}| )*{_VISIBLE})?)"
)
_CHANNEL_RE = re.compile(r"[0-9]*[A-Za-z-][0-9A-Za-z-]*")

_MINOR_TYPES = frozenset({"feat"})
_PATCH_TYPES = frozenset({"fix", "perf"})


class BumpLevel(enum.IntEnum):
    """Release impact of a change; higher values win."""

    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


@dataclass(frozen=True)
class Version:
    """A parsed SemVer 2.0.0 version."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("major", "minor", "patch"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative int, got {value!r}")
        for name, pattern in (("prerelease", _PRERELEASE_ID), ("build", _BUILD_ID)):
            parts = getattr(self, name)
            if not isinstance(parts, tuple) or not all(
                isinstance(part, str) and re.fullmatch(pattern, part) for part in parts
            ):
                raise ValueError(f"invalid {name} identifiers: {parts!r}")

    @property
    def is_prerelease(self) -> bool:
        return bool(self.prerelease)

    @property
    def core(self) -> Version:
        """The ``MAJOR.MINOR.PATCH`` part without prerelease or build."""
        return Version(self.major, self.minor, self.patch)

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text


@dataclass(frozen=True)
class ConventionalCommit:
    """The parsed header of a conventional commit title."""

    type: str
    scope: str | None
    breaking: bool
    description: str

    @property
    def level(self) -> BumpLevel:
        if self.breaking:
            return BumpLevel.MAJOR
        if self.type in _MINOR_TYPES:
            return BumpLevel.MINOR
        if self.type in _PATCH_TYPES:
            return BumpLevel.PATCH
        return BumpLevel.NONE


def parse_version(text: str) -> Version:
    """Parse a strict SemVer 2.0.0 string (no ``v`` prefix, no whitespace)."""
    if not isinstance(text, str):
        raise TypeError(f"version must be a str, got {type(text).__name__}")
    match = _VERSION_RE.fullmatch(text)
    if match is None:
        raise ValueError(f"invalid semantic version: {text!r}")
    prerelease = match.group("prerelease")
    build = match.group("build")
    return Version(
        int(match.group("major")),
        int(match.group("minor")),
        int(match.group("patch")),
        tuple(prerelease.split(".")) if prerelease else (),
        tuple(build.split(".")) if build else (),
    )


def parse_commit_title(title: str) -> ConventionalCommit:
    """Parse a single-line ``type(scope)!: description`` commit title."""
    if not isinstance(title, str):
        raise TypeError(f"commit title must be a str, got {type(title).__name__}")
    match = _TITLE_RE.fullmatch(title)
    if match is None:
        raise ValueError(f"invalid conventional commit title: {title!r}")
    return ConventionalCommit(
        type=match.group("type"),
        scope=match.group("scope"),
        breaking=match.group("breaking") is not None,
        description=match.group("description"),
    )


def analyze_commits(titles: Iterable[str]) -> BumpLevel:
    """Return the highest bump level required by ``titles``."""
    if isinstance(titles, (str, bytes)):
        raise TypeError("titles must be an iterable of str, not a single string")
    level = BumpLevel.NONE
    for index, title in enumerate(titles):
        try:
            commit = parse_commit_title(title)
        except ValueError as exc:
            raise ValueError(f"titles[{index}]: {exc}") from None
        level = max(level, commit.level)
    return level


def _prerelease_key(part: str) -> tuple[int, int, str]:
    # Numeric identifiers sort numerically and before alphanumeric ones.
    if part.isdigit():
        return (0, int(part), "")
    return (1, 0, part)


def compare_versions(a: Version, b: Version) -> int:
    """Compare by SemVer precedence: -1, 0 or 1. Build metadata is ignored."""
    if a.core != b.core:
        return -1 if (a.major, a.minor, a.patch) < (b.major, b.minor, b.patch) else 1
    if a.prerelease == b.prerelease:
        return 0
    if not a.prerelease or not b.prerelease:
        return 1 if not a.prerelease else -1
    key_a = [_prerelease_key(part) for part in a.prerelease]
    key_b = [_prerelease_key(part) for part in b.prerelease]
    return -1 if key_a < key_b else 1


def _bump(version: Version, level: BumpLevel) -> Version:
    """Bump ``version`` to the next stable release for ``level``."""
    if version.is_prerelease:
        # A prerelease of X.Y.Z precedes X.Y.Z, so its base may already
        # cover the requested bump.
        covered = {
            BumpLevel.MAJOR: version.minor == 0 and version.patch == 0,
            BumpLevel.MINOR: version.patch == 0,
            BumpLevel.PATCH: True,
        }[level]
        if covered:
            return version.core
    if level is BumpLevel.MAJOR:
        return Version(version.major + 1, 0, 0)
    if level is BumpLevel.MINOR:
        return Version(version.major, version.minor + 1, 0)
    return Version(version.major, version.minor, version.patch + 1)


def next_version(
    current: Version | str,
    titles: Iterable[str],
    prerelease: str | None = None,
) -> Version:
    """Return the next version after ``current`` for the given commit titles.

    ``prerelease`` names a channel such as ``"alpha"`` or ``"rc"``; when set,
    the result is a ``<base>-<channel>.<n>`` prerelease. The result is always
    strictly greater than ``current`` unless no commit requires a release, in
    which case ``current`` is returned unchanged. Switching to a channel that
    sorts before the current one raises ``ValueError``.
    """
    if isinstance(current, str):
        current = parse_version(current)
    elif not isinstance(current, Version):
        raise TypeError(f"current must be a Version or str, got {type(current).__name__}")
    if prerelease is not None:
        if not isinstance(prerelease, str):
            raise TypeError(f"prerelease must be a str, got {type(prerelease).__name__}")
        if _CHANNEL_RE.fullmatch(prerelease) is None:
            raise ValueError(f"invalid prerelease channel: {prerelease!r}")

    level = analyze_commits(titles)
    if level is BumpLevel.NONE:
        return current

    base = _bump(current, level)
    if prerelease is None:
        return base

    counter = 1
    if (
        base == current.core
        and len(current.prerelease) == 2
        and current.prerelease[0] == prerelease
        and current.prerelease[1].isdigit()
    ):
        counter = int(current.prerelease[1]) + 1
    result = Version(base.major, base.minor, base.patch, (prerelease, str(counter)))
    if compare_versions(result, current) <= 0:
        raise ValueError(f"prerelease {result} would not be greater than {current}")
    return result
