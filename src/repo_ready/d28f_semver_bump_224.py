"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Pure standard library. Public API:

- ``parse_version(text)`` -> ``Version`` (strict SemVer 2.0.0 core + prerelease).
- ``parse_commit_title(title)`` -> ``CommitInfo`` (conventional commit header).
- ``next_version(current, commits, prerelease=None)`` -> ``Version``.

Bump rules, highest wins:

- a breaking change (``!`` after the type/scope, or a ``BREAKING CHANGE:``
  line in the body) bumps MAJOR;
- ``feat`` bumps MINOR;
- ``fix`` and ``perf`` bump PATCH;
- other known types (``docs``, ``chore``, ...) do not bump.

Prerelease handling: when ``prerelease`` is given (e.g. ``"rc.1"``) the result
is a prerelease of the next version (``1.2.0-rc.1``). When the current version
is already a prerelease and no ``prerelease`` label is given, the release is
finalised by dropping the prerelease tag (``1.2.0-rc.1`` -> ``1.2.0``) and no
bump is applied if the core already matches the target.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence, Tuple

__all__ = [
    "BUMP_NONE",
    "BUMP_MAJOR",
    "BUMP_MINOR",
    "BUMP_PATCH",
    "SemverBumpError",
    "Version",
    "CommitInfo",
    "parse_version",
    "parse_commit_title",
    "bump_level",
    "next_version",
]

BUMP_NONE = "none"
BUMP_PATCH = "patch"
BUMP_MINOR = "minor"
BUMP_MAJOR = "major"

_BUMP_ORDER = {BUMP_NONE: 0, BUMP_PATCH: 1, BUMP_MINOR: 2, BUMP_MAJOR: 3}

_NUMERIC = r"(?:0|[1-9][0-9]*)"
_IDENT = r"[0-9A-Za-z-]*[0-9A-Za-z][0-9A-Za-z-]*"
_VERSION_RE = re.compile(
    rf"({_NUMERIC})\.({_NUMERIC})\.({_NUMERIC})"
    rf"(?:-({_IDENT}(?:\.{_IDENT})*))?"
)
_TITLE_RE = re.compile(
    r"([a-z]+)(?:\(([^()\r\n]+)\))?(!)?: ([^\r\n]+)"
)


class SemverBumpError(ValueError):
    """Raised for malformed versions, commit titles or arguments."""


@dataclass(frozen=True)
class Version:
    """A SemVer 2.0.0 version. ``prerelease`` is ``""`` when absent."""

    major: int
    minor: int
    patch: int
    prerelease: str = ""

    def __post_init__(self) -> None:
        for name in ("major", "minor", "patch"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise SemverBumpError(f"{name} must be an int")
            if value < 0:
                raise SemverBumpError(f"{name} must be non-negative")
        if not isinstance(self.prerelease, str):
            raise SemverBumpError("prerelease must be a string")
        if self.prerelease:
            _validate_prerelease(self.prerelease)

    def __str__(self) -> str:
        core = f"{self.major}.{self.minor}.{self.patch}"
        return f"{core}-{self.prerelease}" if self.prerelease else core


@dataclass(frozen=True)
class CommitInfo:
    """Parsed conventional commit title plus breaking-change flag."""

    type: str
    scope: Optional[str]
    description: str
    breaking: bool = False


def _validate_prerelease(text: str) -> None:
    if not isinstance(text, str):
        raise SemverBumpError("prerelease must be a string")
    if not text or not re.fullmatch(rf"{_IDENT}(?:\.{_IDENT})*", text):
        raise SemverBumpError(f"invalid prerelease: {text!r}")
    for ident in text.split("."):
        if ident.isdigit() and len(ident) > 1 and ident[0] == "0":
            raise SemverBumpError(f"numeric prerelease identifier has leading zero: {ident!r}")


def parse_version(text: object) -> Version:
    """Parse a strict ``MAJOR.MINOR.PATCH[-prerelease]`` string.

    No ``v`` prefix, no build metadata, no surrounding whitespace or trailing
    line breaks are accepted.
    """
    if not isinstance(text, str):
        raise SemverBumpError("version must be a string")
    match = _VERSION_RE.fullmatch(text)
    if match is None:
        raise SemverBumpError(f"not a SemVer version: {text!r}")
    major, minor, patch, pre = match.groups()
    if pre is not None:
        _validate_prerelease(pre)
    return Version(int(major), int(minor), int(patch), pre or "")


def parse_commit_title(title: object, body: str = "") -> CommitInfo:
    """Parse a conventional commit title such as ``feat(api)!: drop v1``.

    ``body`` may contain a ``BREAKING CHANGE:`` or ``BREAKING-CHANGE:`` line,
    which also marks the commit as breaking.
    """
    if not isinstance(title, str):
        raise SemverBumpError("title must be a string")
    if not isinstance(body, str):
        raise SemverBumpError("body must be a string")
    match = _TITLE_RE.fullmatch(title)
    if match is None:
        raise SemverBumpError(f"not a conventional commit title: {title!r}")
    ctype, scope, bang, description = match.groups()
    if not description.strip() or description != description.strip():
        raise SemverBumpError("commit description must be non-empty without surrounding spaces")
    breaking = bang == "!"
    for line in body.splitlines():
        if re.fullmatch(r"BREAKING[ -]CHANGE: .+", line.strip()) is not None:
            breaking = True
    return CommitInfo(ctype, scope, description, breaking)


def bump_level(commit: CommitInfo) -> str:
    """Return the bump level a single commit requests."""
    if not isinstance(commit, CommitInfo):
        raise SemverBumpError("commit must be a CommitInfo")
    if commit.breaking:
        return BUMP_MAJOR
    if commit.type == "feat":
        return BUMP_MINOR
    if commit.type in ("fix", "perf"):
        return BUMP_PATCH
    return BUMP_NONE


def _highest_level(levels: Iterable[str]) -> str:
    best = BUMP_NONE
    for level in levels:
        if _BUMP_ORDER[level] > _BUMP_ORDER[best]:
            best = level
    return best


def next_version(
    current: object,
    commits: Sequence[object],
    prerelease: Optional[str] = None,
) -> Version:
    """Return the next version implied by ``commits`` after ``current``.

    ``commits`` is a sequence of ``CommitInfo`` or raw title strings. Raises
    ``SemverBumpError`` for malformed input. The result is always a valid
    ``Version`` (it round-trips through ``parse_version``).
    """
    base = current if isinstance(current, Version) else parse_version(current)
    if not isinstance(commits, (list, tuple)):
        raise SemverBumpError("commits must be a list or tuple")
    infos = []
    for item in commits:
        if isinstance(item, CommitInfo):
            infos.append(item)
        elif isinstance(item, str):
            infos.append(parse_commit_title(item))
        else:
            raise SemverBumpError("each commit must be a CommitInfo or a title string")
    if prerelease is not None:
        if not isinstance(prerelease, str):
            raise SemverBumpError("prerelease must be a string or None")
        _validate_prerelease(prerelease)

    level = _highest_level(bump_level(c) for c in infos)
    major, minor, patch = base.major, base.minor, base.patch

    if base.prerelease and prerelease is None:
        # Finalising a prerelease: the core already is the target if no bump.
        if level == BUMP_NONE:
            return Version(major, minor, patch)
        if level == BUMP_MAJOR and not (minor == 0 and patch == 0):
            major += 1
            minor = patch = 0
        elif level == BUMP_MAJOR:
            return Version(major, minor, patch)
        elif level == BUMP_MINOR and patch != 0:
            minor += 1
            patch = 0
        elif level == BUMP_MINOR:
            return Version(major, minor, patch)
        else:
            return Version(major, minor, patch)
        return Version(major, minor, patch)

    if level == BUMP_MAJOR:
        major, minor, patch = major + 1, 0, 0
    elif level == BUMP_MINOR:
        minor, patch = minor + 1, 0
    elif level == BUMP_PATCH:
        patch += 1
    return Version(major, minor, patch, prerelease or "")
