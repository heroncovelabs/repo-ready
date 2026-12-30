"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Public API:

- ``SemVer``: an immutable, validated semantic version (build metadata kept
  but ignored for precedence). ``SemVer.parse`` is strict: no ``v`` prefix,
  no leading zeros, no surrounding whitespace.
- ``parse_commit_message``: parses the title and ``BREAKING CHANGE:`` footers
  of one conventional commit message into a ``ConventionalCommit``.
- ``bump_for_messages``: the highest ``Bump`` required by a sequence of
  messages (order independent).
- ``next_version``: the version that follows ``current`` for a ``Bump``,
  optionally as a prerelease on a named channel (``rc``, ``beta``, ...).
- ``plan_release``: combines the above into a ``ReleasePlan``.
- ``sort_versions``: deterministic ascending SemVer precedence order.

Rules: a breaking change (``type!:`` or a ``BREAKING CHANGE:`` /
``BREAKING-CHANGE:`` footer) is MAJOR; ``feat`` is MINOR; ``fix`` and ``perf``
are PATCH; any other well-formed type is NONE. A bump applied to a prerelease
whose core already covers that bump releases that core (``1.2.0-rc.1`` +
PATCH -> ``1.2.0``), as in the usual release-candidate workflow.

Malformed values raise ``SemVerBumpError`` (a ``ValueError``); values of the
wrong Python type raise ``TypeError``. Standard library only.
"""

from __future__ import annotations

import enum
import re
from dataclasses import dataclass

__all__ = [
    "MAX_COMPONENT",
    "Bump",
    "ConventionalCommit",
    "ReleasePlan",
    "SemVer",
    "SemVerBumpError",
    "bump_for_messages",
    "next_version",
    "parse_commit_message",
    "plan_release",
    "sort_versions",
]

MAX_COMPONENT = 2**63 - 1

_NUMERIC_ID = r"0|[1-9][0-9]*"
_ALNUM_ID = r"[0-9]*[A-Za-z-][0-9A-Za-z-]*"
_PRE_ID = rf"(?:{_NUMERIC_ID}|{_ALNUM_ID})"
_SEMVER_RE = re.compile(
    rf"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)"
    rf"(?:-({_PRE_ID}(?:\.{_PRE_ID})*))?"
    rf"(?:\+([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?"
)
_TITLE_RE = re.compile(
    r"([A-Za-z]+)(?:\(([^()\r\n]+)\))?(!)?: ([^\r\n]*\S)"
)
_FOOTER_RE = re.compile(r"BREAKING[ -]CHANGE: .*\S")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")


class SemVerBumpError(ValueError):
    """Raised for malformed versions, channels, commit messages or inputs."""


class Bump(enum.IntEnum):
    """Release level, ordered so that ``max`` yields the strongest bump."""

    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


_TYPE_BUMPS = {"feat": Bump.MINOR, "fix": Bump.PATCH, "perf": Bump.PATCH}


def _check_component(name: str, value: object) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    if not 0 <= value <= MAX_COMPONENT:
        raise SemVerBumpError(f"{name} must be between 0 and {MAX_COMPONENT}")
    return value


def _check_identifiers(prerelease: object) -> tuple[str, ...]:
    if type(prerelease) is not tuple:
        raise TypeError("prerelease must be a tuple of str")
    for ident in prerelease:
        if type(ident) is not str:
            raise TypeError("prerelease identifiers must be str")
        if not _is_valid_identifier(ident):
            raise SemVerBumpError(f"invalid prerelease identifier: {ident!r}")
    return prerelease


def _is_valid_identifier(ident: str) -> bool:
    return re.fullmatch(_PRE_ID, ident) is not None


def _check_build(build: object) -> tuple[str, ...]:
    if type(build) is not tuple:
        raise TypeError("build must be a tuple of str")
    for ident in build:
        if type(ident) is not str:
            raise TypeError("build identifiers must be str")
        if re.fullmatch(r"[0-9A-Za-z-]+", ident) is None:
            raise SemVerBumpError(f"invalid build identifier: {ident!r}")
    return build


@dataclass(frozen=True)
class SemVer:
    """A validated SemVer 2.0.0 version."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _check_component("major", self.major)
        _check_component("minor", self.minor)
        _check_component("patch", self.patch)
        _check_identifiers(self.prerelease)
        _check_build(self.build)

    @classmethod
    def parse(cls, text: object) -> SemVer:
        """Parse ``MAJOR.MINOR.PATCH[-pre][+build]`` strictly."""
        if type(text) is not str:
            raise TypeError(f"version must be a str, not {type(text).__name__}")
        match = _SEMVER_RE.fullmatch(text)
        if match is None:
            raise SemVerBumpError(f"not a SemVer 2.0.0 version: {text!r}")
        major, minor, patch, pre, build = match.groups()
        return cls(
            int(major),
            int(minor),
            int(patch),
            tuple(pre.split(".")) if pre else (),
            tuple(build.split(".")) if build else (),
        )

    @property
    def core(self) -> tuple[int, int, int]:
        return (self.major, self.minor, self.patch)

    def precedence_key(self) -> tuple[object, ...]:
        """Sort key implementing SemVer precedence (build metadata ignored)."""
        if not self.prerelease:
            return (self.core, 1)
        idents = tuple(
            (0, int(ident), "") if ident.isdigit() else (1, 0, ident)
            for ident in self.prerelease
        )
        return (self.core, 0, idents)

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text


@dataclass(frozen=True)
class ConventionalCommit:
    """One parsed conventional commit message."""

    type: str
    scope: str | None
    description: str
    breaking: bool
    title: str

    @property
    def bump(self) -> Bump:
        if self.breaking:
            return Bump.MAJOR
        return _TYPE_BUMPS.get(self.type, Bump.NONE)


@dataclass(frozen=True)
class ReleasePlan:
    """Result of ``plan_release``.

    ``breaking_titles`` is the sorted tuple of titles of breaking commits.
    """

    current: SemVer
    bump: Bump
    next_version: SemVer
    breaking_titles: tuple[str, ...]


def parse_commit_message(message: object) -> ConventionalCommit:
    """Parse a conventional commit message (title line plus optional body)."""
    if type(message) is not str:
        raise TypeError(f"message must be a str, not {type(message).__name__}")
    lines = message.replace("\r\n", "\n").split("\n")
    title = lines[0].strip()
    if not title:
        raise SemVerBumpError("commit message has an empty title")
    if _CONTROL_RE.search(title):
        raise SemVerBumpError("commit title contains control characters")
    match = _TITLE_RE.fullmatch(title)
    if match is None:
        raise SemVerBumpError(f"not a conventional commit title: {title!r}")
    commit_type, scope, bang, description = match.groups()
    footer = any(_FOOTER_RE.fullmatch(line.rstrip()) for line in lines[1:])
    return ConventionalCommit(
        type=commit_type.lower(),
        scope=scope,
        description=description,
        breaking=bang is not None or footer,
        title=title,
    )


def bump_for_messages(messages: object) -> Bump:
    """Return the strongest bump required by ``messages`` (order independent)."""
    return plan_release(SemVer(0, 0, 0), messages).bump


def next_version(
    current: object, bump: object, channel: str | None = None
) -> SemVer:
    """Return the version after ``current`` for ``bump``.

    With ``channel`` the result is a prerelease ``<core>-<channel>.<n>``;
    ``n`` continues an existing ``<channel>.<n>`` prerelease of the same core,
    otherwise it starts at 1. Without ``channel`` a prerelease collapses to its
    release core when the bump is already covered by it.
    """
    current_v = _as_version(current)
    if type(bump) is not Bump:
        raise TypeError(f"bump must be a Bump, not {type(bump).__name__}")
    if bump is Bump.NONE:
        raise SemVerBumpError("Bump.NONE has no next version; use plan_release")
    if channel is not None:
        _check_channel(channel)

    core = _bumped_core(current_v, bump)
    if channel is None:
        return SemVer(*core)

    number = 1
    if (
        current_v.prerelease
        and current_v.core == core
        and len(current_v.prerelease) == 2
        and current_v.prerelease[0] == channel
        and current_v.prerelease[1].isdigit()
    ):
        number = int(current_v.prerelease[1]) + 1
        _check_component("prerelease number", number)
    return SemVer(*core, prerelease=(channel, str(number)))


def plan_release(
    current: object, messages: object, channel: str | None = None
) -> ReleasePlan:
    """Plan the next release from ``current`` and a sequence of messages.

    ``messages`` must be a list or tuple of commit messages; an empty sequence
    means no releasable change (``Bump.NONE``, version unchanged).
    """
    current_v = _as_version(current)
    if type(messages) not in (list, tuple):
        raise TypeError("messages must be a list or tuple of str")
    commits = [parse_commit_message(message) for message in messages]
    bump = Bump.NONE
    for commit in commits:
        bump = max(bump, commit.bump)
    breaking = tuple(sorted(commit.title for commit in commits if commit.breaking))
    if bump is Bump.NONE:
        version = current_v
    else:
        version = next_version(current_v, bump, channel)
    return ReleasePlan(current_v, bump, version, breaking)


def sort_versions(versions: object) -> tuple[SemVer, ...]:
    """Return ``SemVer`` values in ascending precedence order."""
    if type(versions) not in (list, tuple):
        raise TypeError("versions must be a list or tuple of SemVer")
    for version in versions:
        if type(version) is not SemVer:
            raise TypeError("versions must contain only SemVer values")
    return tuple(sorted(versions, key=SemVer.precedence_key))


def _as_version(value: object) -> SemVer:
    if type(value) is SemVer:
        return value
    if type(value) is str:
        return SemVer.parse(value)
    raise TypeError(f"current must be a SemVer or str, not {type(value).__name__}")


def _check_channel(channel: object) -> None:
    if type(channel) is not str:
        raise TypeError(f"channel must be a str, not {type(channel).__name__}")
    if not _is_valid_identifier(channel):
        raise SemVerBumpError(f"invalid channel identifier: {channel!r}")
    if channel.isdigit():
        raise SemVerBumpError("channel must not be purely numeric")


def _bumped_core(current: SemVer, bump: Bump) -> tuple[int, int, int]:
    major, minor, patch = current.core
    if current.prerelease:
        # The prerelease core already covers the bump when it is zero below it.
        if bump is Bump.PATCH:
            return (major, minor, patch)
        if bump is Bump.MINOR and patch == 0:
            return (major, minor, patch)
        if bump is Bump.MAJOR and minor == 0 and patch == 0:
            return (major, minor, patch)
    if bump is Bump.MAJOR:
        return (_bump_component(major), 0, 0)
    if bump is Bump.MINOR:
        return (major, _bump_component(minor), 0)
    return (major, minor, _bump_component(patch))


def _bump_component(value: int) -> int:
    if value + 1 > MAX_COMPONENT:
        raise SemVerBumpError(f"version component would exceed {MAX_COMPONENT}")
    return value + 1
