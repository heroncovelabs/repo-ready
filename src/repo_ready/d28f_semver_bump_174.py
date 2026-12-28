"""Compute the next SemVer 2.0.0 version from conventional commit messages.

Rules:

- ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footers, or a ``!`` before the
  colon of the header (``feat!: ...``), request a ``major`` bump.
- ``feat`` requests a ``minor`` bump; ``fix`` requests a ``patch`` bump.
- Any other well-formed conventional type (``docs``, ``chore``, ...) requests
  no bump.
- The strongest level across all messages wins, so the result does not depend
  on the order of the input.

A bump resets the lower numeric fields and clears any prerelease of the
current version.  An optional ``prerelease`` identifier (for example ``"rc.1"``)
is appended to the result.  Malformed versions, prerelease identifiers or
commit messages raise ``SemverBumpError``; wrong argument types raise
``TypeError``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

__all__ = [
    "Bump",
    "CommitBump",
    "SemverBumpError",
    "Version",
    "bump_level",
    "bump_version",
    "next_version",
    "parse_commit",
    "parse_version",
]

Bump = Literal["major", "minor", "patch"]


class SemverBumpError(ValueError):
    """Raised for malformed versions, prerelease identifiers or commit messages."""


_IDENT = r"(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_IDENT_RE = re.compile(_IDENT)
_PRERELEASE_RE = re.compile(rf"{_IDENT}(?:\.{_IDENT})*")
_BUILD_RE = re.compile(r"[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*")
_VERSION_RE = re.compile(
    r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)"
    rf"(?:-({_PRERELEASE_RE.pattern}))?(?:\+({_BUILD_RE.pattern}))?"
)
_HEADER_RE = re.compile(
    r"(?P<type>[A-Za-z]+)(?:\((?P<scope>[^()\r\n]+)\))?(?P<bang>!)?:[ ]+(?P<description>\S.*)"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: \S", re.MULTILINE)

_RANK: dict[str | None, int] = {None: 0, "patch": 1, "minor": 2, "major": 3}
_TYPE_BUMP: dict[str, Bump] = {"feat": "minor", "fix": "patch"}


@dataclass(frozen=True)
class Version:
    """A SemVer 2.0.0 version; ``build`` metadata is not kept."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("major", "minor", "patch"):
            value = getattr(self, name)
            if type(value) is not int:
                raise TypeError(f"{name} must be an int")
            if value < 0:
                raise SemverBumpError(f"{name} must not be negative")
        if not isinstance(self.prerelease, tuple) or not all(
            isinstance(part, str) for part in self.prerelease
        ):
            raise TypeError("prerelease must be a tuple of str")
        for part in self.prerelease:
            if not _IDENT_RE.fullmatch(part):
                raise SemverBumpError(f"invalid prerelease identifier: {part!r}")

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        return text


@dataclass(frozen=True)
class CommitBump:
    """The parsed header of one conventional commit message."""

    commit_type: str
    scope: str | None
    description: str
    breaking: bool
    level: Bump | None


def parse_version(text: str) -> Version:
    """Parse a strict SemVer 2.0.0 string such as ``"1.2.3-rc.1+build.5"``."""
    if not isinstance(text, str):
        raise TypeError("version must be a str")
    match = _VERSION_RE.fullmatch(text)
    if match is None:
        raise SemverBumpError(f"not a SemVer 2.0.0 version: {text!r}")
    major, minor, patch, prerelease, _build = match.groups()
    pre = tuple(prerelease.split(".")) if prerelease else ()
    return Version(int(major), int(minor), int(patch), pre)


def parse_commit(message: str) -> CommitBump:
    """Parse a conventional commit message and classify its version impact."""
    if not isinstance(message, str):
        raise TypeError("commit message must be a str")
    lines = message.splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.fullmatch(header)
    if match is None:
        raise SemverBumpError(f"not a conventional commit title: {header!r}")
    commit_type = match.group("type").lower()
    breaking = bool(match.group("bang")) or _BREAKING_FOOTER_RE.search(message) is not None
    level: Bump | None
    if breaking:
        level = "major"
    else:
        level = _TYPE_BUMP.get(commit_type)
    return CommitBump(
        commit_type=commit_type,
        scope=match.group("scope"),
        description=match.group("description").strip(),
        breaking=breaking,
        level=level,
    )


def bump_level(messages: Iterable[str]) -> Bump | None:
    """Return the strongest bump requested by ``messages``, or ``None``."""
    if isinstance(messages, str):
        raise TypeError("messages must be an iterable of str, not str")
    strongest: Bump | None = None
    for message in messages:
        level = parse_commit(message).level
        if _RANK[level] > _RANK[strongest]:
            strongest = level
    return strongest


def bump_version(
    current: str | Version, level: Bump | None, prerelease: str | None = None
) -> Version:
    """Apply ``level`` to ``current``.

    ``level=None`` keeps the numeric fields.  If ``level`` is ``None`` and no
    ``prerelease`` is given, ``current`` is returned unchanged.
    """
    version = current if isinstance(current, Version) else parse_version(current)
    if level is not None and level not in _RANK:
        raise SemverBumpError(f"unknown bump level: {level!r}")
    if prerelease is not None and not isinstance(prerelease, str):
        raise TypeError("prerelease must be a str or None")
    if level is None and prerelease is None:
        return version
    major, minor, patch = version.major, version.minor, version.patch
    if level == "major":
        major, minor, patch = major + 1, 0, 0
    elif level == "minor":
        minor, patch = minor + 1, 0
    elif level == "patch":
        patch += 1
    pre: tuple[str, ...] = ()
    if prerelease is not None:
        if not _PRERELEASE_RE.fullmatch(prerelease):
            raise SemverBumpError(f"invalid prerelease identifier: {prerelease!r}")
        pre = tuple(prerelease.split("."))
    return Version(major, minor, patch, pre)


def next_version(
    current: str | Version, messages: Iterable[str], prerelease: str | None = None
) -> str:
    """Return the next version string for ``current`` given commit ``messages``."""
    return str(bump_version(current, bump_level(messages), prerelease))
