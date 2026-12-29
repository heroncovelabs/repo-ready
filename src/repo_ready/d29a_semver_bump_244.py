"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Public API:

- :func:`parse_version` parses and validates a strict SemVer 2.0.0 string.
- :func:`parse_commit` parses one conventional commit message.
- :func:`classify_commits` parses many messages into a deterministic tuple.
- :func:`determine_bump` returns the highest :class:`BumpLevel` implied.
- :func:`next_version` applies the bump, with optional prerelease handling.

Bump rules: a breaking change (``type!:`` or a ``BREAKING CHANGE:`` /
``BREAKING-CHANGE:`` footer) bumps major; ``feat`` bumps minor; ``fix`` and
``perf`` bump patch; every other conventional type does not bump.

Prerelease rules: when ``prerelease`` is given, the result carries the label
with a counter (``1.2.0-rc.1``).  Repeating the same label on the same core
version increments the counter.  A stable version that is already a
prerelease collapses to its core when the only implied bump is ``patch``
(or none), so ``1.2.0-rc.1`` plus a ``fix`` becomes ``1.2.0``.

Only the Python standard library is used.  Inputs are validated strictly:
wrong types raise :class:`TypeError`; malformed values raise
:class:`SemverBumpError` (a :class:`ValueError` subclass).
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from enum import IntEnum

__all__ = [
    "BumpLevel",
    "CommitInfo",
    "InvalidVersionError",
    "MalformedCommitError",
    "SemverBumpError",
    "Version",
    "classify_commits",
    "determine_bump",
    "next_version",
    "parse_commit",
    "parse_version",
]


class SemverBumpError(ValueError):
    """Base class for invalid versions, commits, or prerelease labels."""


class InvalidVersionError(SemverBumpError):
    """Raised when a string is not a valid SemVer 2.0.0 version."""


class MalformedCommitError(SemverBumpError):
    """Raised when a commit message is not a conventional commit title."""


class BumpLevel(IntEnum):
    """Size of a version bump, ordered so that ``max`` picks the largest."""

    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


_NUMERIC_ID = r"0|[1-9][0-9]*"
_ALNUM_ID = r"[0-9]*[A-Za-z-][0-9A-Za-z-]*"
_SEMVER_RE = re.compile(
    rf"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)"
    rf"(?:-((?:{_NUMERIC_ID}|{_ALNUM_ID})(?:\.(?:{_NUMERIC_ID}|{_ALNUM_ID}))*))?"
    rf"(?:\+([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?"
)
_TITLE_RE = re.compile(
    r"(?P<type>[a-z]+)(?:\((?P<scope>[^()\r\n]+)\))?(?P<bang>!)?: (?P<desc>\S.*)"
)
_FOOTER_RE = re.compile(r"BREAKING[ -]CHANGE: \S")

_TYPE_LEVELS = {"feat": BumpLevel.MINOR, "fix": BumpLevel.PATCH, "perf": BumpLevel.PATCH}


@dataclass(frozen=True)
class Version:
    """A validated SemVer 2.0.0 version.

    ``prerelease`` and ``build`` hold dot-separated identifiers as tuples.
    """

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("major", "minor", "patch"):
            value = getattr(self, name)
            if type(value) is not int:
                raise TypeError(f"{name} must be an int, got {type(value).__name__}")
            if value < 0:
                raise InvalidVersionError(f"{name} must be non-negative, got {value}")
        for name in ("prerelease", "build"):
            value = getattr(self, name)
            if not isinstance(value, tuple) or not all(isinstance(i, str) for i in value):
                raise TypeError(f"{name} must be a tuple of str")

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
class CommitInfo:
    """One parsed conventional commit title."""

    type: str
    scope: str | None
    description: str
    breaking: bool
    level: BumpLevel


def parse_version(text: str) -> Version:
    """Parse a strict SemVer 2.0.0 string such as ``1.2.3-rc.1+build.5``.

    Leading ``v``, leading zeros, and surrounding whitespace are rejected.
    """
    if not isinstance(text, str):
        raise TypeError(f"version must be a str, got {type(text).__name__}")
    match = _SEMVER_RE.fullmatch(text)
    if match is None:
        raise InvalidVersionError(f"invalid SemVer 2.0.0 version: {text!r}")
    major, minor, patch, pre, build = match.groups()
    return Version(
        int(major),
        int(minor),
        int(patch),
        tuple(pre.split(".")) if pre else (),
        tuple(build.split(".")) if build else (),
    )


def parse_commit(message: str) -> CommitInfo:
    """Parse a conventional commit message and classify its bump level.

    Only the first line is the title.  A ``!`` after the type/scope, or a
    ``BREAKING CHANGE:`` footer line anywhere in the body, marks a breaking
    change.
    """
    if not isinstance(message, str):
        raise TypeError(f"commit message must be a str, got {type(message).__name__}")
    lines = message.strip().splitlines()
    if not lines:
        raise MalformedCommitError("empty commit message")
    title = lines[0].strip()
    match = _TITLE_RE.fullmatch(title)
    if match is None:
        raise MalformedCommitError(f"malformed conventional commit title: {title!r}")
    commit_type = match.group("type")
    breaking = match.group("bang") is not None or any(
        _FOOTER_RE.match(line.strip()) for line in lines[1:]
    )
    if breaking:
        level = BumpLevel.MAJOR
    else:
        level = _TYPE_LEVELS.get(commit_type, BumpLevel.NONE)
    return CommitInfo(
        type=commit_type,
        scope=match.group("scope"),
        description=match.group("desc"),
        breaking=breaking,
        level=level,
    )


def classify_commits(messages: Iterable[str]) -> tuple[CommitInfo, ...]:
    """Parse every message; return them sorted by level (desc), type, scope, description.

    A bare ``str`` is rejected because it would be iterated character by
    character.  Malformed messages raise :class:`MalformedCommitError`.
    """
    if isinstance(messages, str):
        raise TypeError("messages must be an iterable of str, not a single str")
    parsed = [parse_commit(message) for message in messages]
    parsed.sort(key=lambda c: (-int(c.level), c.type, c.scope or "", c.description))
    return tuple(parsed)


def determine_bump(messages: Iterable[str]) -> BumpLevel:
    """Return the largest bump implied by the messages (``NONE`` when empty)."""
    return max(
        (commit.level for commit in classify_commits(messages)),
        default=BumpLevel.NONE,
    )


def _validate_label(label: str) -> str:
    if not isinstance(label, str):
        raise TypeError(f"prerelease must be a str, got {type(label).__name__}")
    try:
        parsed = parse_version(f"0.0.0-{label}")
    except InvalidVersionError:
        raise SemverBumpError(f"invalid prerelease label: {label!r}") from None
    if parsed.build or len(parsed.prerelease) != 1 or parsed.prerelease[0].isdigit():
        raise SemverBumpError(f"invalid prerelease label: {label!r}")
    return label


def next_version(
    current: str | Version,
    messages: Iterable[str],
    *,
    prerelease: str | None = None,
) -> Version:
    """Return the next version after applying the bump implied by ``messages``.

    ``current`` may be a version string or a :class:`Version`.  Build metadata
    is dropped from the result.  With no bump and no ``prerelease`` the
    stable core of ``current`` is returned.  See the module docstring for the
    prerelease rules.
    """
    if isinstance(current, str):
        base = parse_version(current)
    elif isinstance(current, Version):
        base = current
    else:
        raise TypeError(f"current must be a str or Version, got {type(current).__name__}")
    if prerelease is not None:
        prerelease = _validate_label(prerelease)
    level = determine_bump(messages)

    major, minor, patch = base.core
    if level is BumpLevel.MAJOR:
        core = (major + 1, 0, 0)
    elif level is BumpLevel.MINOR:
        core = (major, minor + 1, 0)
    elif level is BumpLevel.PATCH and not base.prerelease:
        core = (major, minor, patch + 1)
    else:
        # No bump, or a patch on a prerelease that collapses to its core.
        core = base.core

    if prerelease is None:
        return Version(*core)

    same_series = (
        base.prerelease[:1] == (prerelease,)
        and len(base.prerelease) == 2
        and base.prerelease[1].isdigit()
        and core == base.core
    )
    if same_series:
        counter = int(base.prerelease[1]) + 1
    else:
        counter = 1
    return Version(*core, prerelease=(prerelease, str(counter)))
