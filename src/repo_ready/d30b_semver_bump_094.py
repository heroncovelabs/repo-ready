"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Pure standard library (variant d30b-094). ``next_version`` takes the current
version and an ordered sequence of commit titles such as ``feat(api): add x``
and returns a ``BumpResult``:

- A ``!`` before the colon (``feat!: ...``) marks a breaking change -> major.
- ``feat`` -> minor; ``fix`` and ``perf`` -> patch; any other type -> no bump.
- The strongest bump across all titles wins, so title order never matters.
- With no releasable commits the version is returned unchanged.
- From a prerelease such as ``1.2.0-rc.1`` a bump that the pending release
  already covers finalises it (``1.2.0``) instead of skipping a release.
- ``prerelease="rc"`` produces ``<target>-rc.1``, or increments the counter
  when the current version is already an ``rc`` of the same target.
- Build metadata on the current version is accepted and dropped.

Invalid input raises ``TypeError`` (wrong types) or ``SemverBumpError``
(a ``ValueError``) naming the offending argument or title index.
"""

from __future__ import annotations

import enum
import re
from dataclasses import dataclass
from typing import Sequence

__all__ = [
    "BumpKind",
    "BumpResult",
    "CommitTitle",
    "SemverBumpError",
    "Version",
    "classify_commits",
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
_COMMIT_RE = re.compile(
    r"(?P<type>[a-z]+)"
    r"(?:\((?P<scope>[A-Za-z0-9][A-Za-z0-9._/-]*)\))?"
    r"(?P<breaking>!)?"
    r": (?P<description>\S(?:.*\S)?)"
)
_LABEL_RE = re.compile(r"[0-9]*[A-Za-z-][0-9A-Za-z-]*")


class SemverBumpError(ValueError):
    """Raised when a version, commit title or prerelease label is malformed."""


class BumpKind(enum.IntEnum):
    """Release impact, ordered so that ``max`` picks the strongest bump."""

    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


_TYPE_BUMPS = {"feat": BumpKind.MINOR, "fix": BumpKind.PATCH, "perf": BumpKind.PATCH}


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
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an int")
            if value < 0:
                raise SemverBumpError(f"{name} must be non-negative")
        for name, pattern in (("prerelease", _PRERELEASE_ID), ("build", _BUILD_ID)):
            parts = getattr(self, name)
            if not isinstance(parts, tuple):
                raise TypeError(f"{name} must be a tuple of str")
            for part in parts:
                if not isinstance(part, str) or re.fullmatch(pattern, part) is None:
                    raise SemverBumpError(f"{name} identifier is invalid")

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text


@dataclass(frozen=True)
class CommitTitle:
    """A parsed conventional commit title."""

    type: str
    scope: str | None
    breaking: bool
    description: str

    @property
    def bump(self) -> BumpKind:
        if self.breaking:
            return BumpKind.MAJOR
        return _TYPE_BUMPS.get(self.type, BumpKind.NONE)


@dataclass(frozen=True)
class BumpResult:
    """Outcome of ``next_version``."""

    previous: Version
    next: Version
    bump: BumpKind

    @property
    def changed(self) -> bool:
        return self.next != self.previous


def _require_str(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    return value


def parse_version(text: str) -> Version:
    """Parse a strict ``MAJOR.MINOR.PATCH[-PRERELEASE][+BUILD]`` string."""
    match = _VERSION_RE.fullmatch(_require_str(text, "version"))
    if match is None:
        raise SemverBumpError("version is not a valid SemVer 2.0.0 string")
    prerelease = match["prerelease"]
    build = match["build"]
    return Version(
        int(match["major"]),
        int(match["minor"]),
        int(match["patch"]),
        tuple(prerelease.split(".")) if prerelease else (),
        tuple(build.split(".")) if build else (),
    )


def parse_commit_title(title: str) -> CommitTitle:
    """Parse ``type(scope)!: description``; scope and ``!`` are optional."""
    match = _COMMIT_RE.fullmatch(_require_str(title, "commit title"))
    if match is None:
        raise SemverBumpError("commit title is not a conventional commit")
    return CommitTitle(
        type=match["type"],
        scope=match["scope"],
        breaking=match["breaking"] is not None,
        description=match["description"],
    )


def classify_commits(titles: Sequence[str]) -> BumpKind:
    """Return the strongest bump required by ``titles`` (``NONE`` if empty)."""
    if isinstance(titles, (str, bytes)) or not isinstance(titles, Sequence):
        raise TypeError("titles must be a sequence of str")
    bump = BumpKind.NONE
    for index, title in enumerate(titles):
        try:
            commit = parse_commit_title(title)
        except SemverBumpError:
            raise SemverBumpError(
                f"titles[{index}] is not a conventional commit"
            ) from None
        except TypeError:
            raise TypeError(f"titles[{index}] must be a str") from None
        bump = max(bump, commit.bump)
    return bump


def _identifier_key(identifier: str) -> tuple[int, int | str]:
    # Numeric identifiers sort before alphanumeric ones (SemVer 11.4.3).
    if identifier.isdigit():
        return (0, int(identifier))
    return (1, identifier)


def compare_versions(a: Version, b: Version) -> int:
    """Return -1, 0 or 1 by SemVer precedence; build metadata is ignored."""
    core_a = (a.major, a.minor, a.patch)
    core_b = (b.major, b.minor, b.patch)
    if core_a != core_b:
        return -1 if core_a < core_b else 1
    if a.prerelease == b.prerelease:
        return 0
    # A release outranks any of its prereleases (SemVer 11.3).
    if not a.prerelease:
        return 1
    if not b.prerelease:
        return -1
    key_a = [_identifier_key(part) for part in a.prerelease]
    key_b = [_identifier_key(part) for part in b.prerelease]
    return -1 if key_a < key_b else 1


def _release_target(current: Version, bump: BumpKind) -> Version:
    major, minor, patch = current.major, current.minor, current.patch
    pending = bool(current.prerelease)
    if bump is BumpKind.MAJOR:
        if pending and minor == 0 and patch == 0:
            return Version(major, 0, 0)
        return Version(major + 1, 0, 0)
    if bump is BumpKind.MINOR:
        if pending and patch == 0:
            return Version(major, minor, 0)
        return Version(major, minor + 1, 0)
    if pending:
        return Version(major, minor, patch)
    return Version(major, minor, patch + 1)


def _prerelease_of(target: Version, current: Version, label: str) -> Version:
    counter = 1
    same_target = (current.major, current.minor, current.patch) == (
        target.major,
        target.minor,
        target.patch,
    )
    if same_target and len(current.prerelease) == 2:
        current_label, current_counter = current.prerelease
        if current_label == label and current_counter.isdigit():
            counter = int(current_counter) + 1
    return Version(target.major, target.minor, target.patch, (label, str(counter)))


def next_version(
    current: str | Version,
    titles: Sequence[str],
    prerelease: str | None = None,
) -> BumpResult:
    """Compute the version that follows ``current`` given commit ``titles``.

    ``prerelease`` is an optional single identifier (for example ``"rc"``);
    the result must outrank ``current``, so moving from ``beta`` back to
    ``alpha`` on the same target raises ``SemverBumpError``. Without
    releasable commits ``current`` is returned unchanged, label or not.
    """
    if isinstance(current, Version):
        previous = current
    else:
        previous = parse_version(_require_str(current, "current"))
    if prerelease is not None:
        _require_str(prerelease, "prerelease")
        if _LABEL_RE.fullmatch(prerelease) is None:
            raise SemverBumpError(
                "prerelease must be a single non-numeric identifier of [0-9A-Za-z-]"
            )
    bump = classify_commits(titles)
    if bump is BumpKind.NONE:
        return BumpResult(previous, previous, bump)
    target = _release_target(previous, bump)
    if prerelease is not None:
        target = _prerelease_of(target, previous, prerelease)
    if compare_versions(target, previous) <= 0:
        raise SemverBumpError(
            f"next version {target} would not outrank current version {previous}"
        )
    return BumpResult(previous, target, bump)
