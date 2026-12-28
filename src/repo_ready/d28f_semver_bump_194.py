"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Pure standard library (variant d28f-194). Typical use::

    result = next_version("1.4.2", ["feat(cli): add --json", "fix: typo"])
    str(result.next)  # "1.5.0"

Rules:

- Commit titles must follow ``type(scope)!: description``. ``feat`` is a
  minor bump, ``fix`` and ``perf`` are patch bumps, any other type is no
  bump, and a ``!`` marker is a breaking change (major bump). Types are
  case-insensitive. Malformed titles raise ``SemverBumpError``.
- The highest level across all titles wins; no titles (or only non-releasing
  types) leave the version unchanged.
- Bumping a prerelease reuses its release line when that already covers the
  bump: ``1.2.0-rc.1`` + ``feat`` releases ``1.2.0`` while ``1.2.3-rc.1`` +
  ``feat`` releases ``1.3.0``.
- With ``prerelease="rc"`` the result is ``<release>-rc.N``: ``N`` continues
  the current counter when the release line and label match, else starts at 1.
  A result that would not sort above the current version is rejected.
- Build metadata is parsed and validated but never carried over.
"""

from __future__ import annotations

import enum
import re
from dataclasses import dataclass
from typing import Sequence

__all__ = [
    "BumpLevel",
    "BumpResult",
    "CommitInfo",
    "SemverBumpError",
    "Version",
    "classify_commit",
    "next_version",
]

_NUMERIC = r"0|[1-9][0-9]*"
_PRE_ID = r"(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_BUILD_ID = r"[0-9A-Za-z-]+"
_VERSION_RE = re.compile(
    rf"({_NUMERIC})\.({_NUMERIC})\.({_NUMERIC})"
    rf"(?:-({_PRE_ID}(?:\.{_PRE_ID})*))?"
    rf"(?:\+({_BUILD_ID}(?:\.{_BUILD_ID})*))?"
)
_PRE_ID_RE = re.compile(_PRE_ID)
_BUILD_ID_RE = re.compile(_BUILD_ID)
_TITLE_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<breaking>!)?: (?P<description>\S.*)"
)

_MINOR_TYPES = frozenset({"feat"})
_PATCH_TYPES = frozenset({"fix", "perf"})


class SemverBumpError(ValueError):
    """Raised for malformed versions, commit titles or prerelease labels."""


class BumpLevel(enum.IntEnum):
    """Release impact of a change, ordered from least to most significant."""

    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


@dataclass(frozen=True)
class Version:
    """A validated SemVer 2.0.0 version; ordering follows SemVer precedence."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("major", "minor", "patch"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise SemverBumpError(f"{name} must be a non-negative integer")
        _check_identifiers(self.prerelease, _PRE_ID_RE, "prerelease")
        _check_identifiers(self.build, _BUILD_ID_RE, "build")

    @classmethod
    def parse(cls, text: str) -> Version:
        """Parse a strict ``MAJOR.MINOR.PATCH[-pre][+build]`` string."""
        if not isinstance(text, str):
            raise SemverBumpError("version must be a string")
        match = _VERSION_RE.fullmatch(text)
        if match is None:
            raise SemverBumpError(f"invalid semantic version: {text!r}")
        major, minor, patch, pre, build = match.groups()
        return cls(
            int(major),
            int(minor),
            int(patch),
            tuple(pre.split(".")) if pre else (),
            tuple(build.split(".")) if build else (),
        )

    @property
    def is_prerelease(self) -> bool:
        return bool(self.prerelease)

    def release(self) -> Version:
        """Return the version without prerelease and build metadata."""
        return Version(self.major, self.minor, self.patch)

    def precedence_key(self) -> tuple:
        """Sort key implementing SemVer 2.0.0 precedence (build is ignored)."""
        core = (self.major, self.minor, self.patch)
        if not self.prerelease:
            return (core, 1, ())
        ids = tuple(
            (0, int(part), "") if part.isdigit() else (1, 0, part) for part in self.prerelease
        )
        return (core, 0, ids)

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self.precedence_key() < other.precedence_key()

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text


@dataclass(frozen=True)
class CommitInfo:
    """A parsed conventional commit title."""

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


@dataclass(frozen=True)
class BumpResult:
    """Outcome of ``next_version``."""

    current: Version
    next: Version
    level: BumpLevel
    breaking: tuple[str, ...]

    @property
    def changed(self) -> bool:
        return self.next != self.current


def _check_identifiers(ids: object, pattern: re.Pattern[str], label: str) -> None:
    if not isinstance(ids, tuple):
        raise SemverBumpError(f"{label} must be a tuple of identifiers")
    for part in ids:
        if not isinstance(part, str) or pattern.fullmatch(part) is None:
            raise SemverBumpError(f"invalid {label} identifier: {part!r}")


def classify_commit(title: str) -> CommitInfo:
    """Parse a single-line conventional commit title."""
    if not isinstance(title, str):
        raise SemverBumpError("commit title must be a string")
    match = _TITLE_RE.fullmatch(title)
    if match is None or title != title.strip():
        raise SemverBumpError(f"malformed conventional commit title: {title!r}")
    scope = match.group("scope")
    return CommitInfo(
        type=match.group("type").lower(),
        scope=scope.strip() if scope is not None else None,
        breaking=match.group("breaking") is not None,
        description=match.group("description"),
    )


def _bump_release(current: Version, level: BumpLevel) -> Version:
    """Return the release version for ``level``, reusing a prerelease's line."""
    major, minor, patch = current.major, current.minor, current.patch
    if current.is_prerelease:
        if level is BumpLevel.PATCH:
            return current.release()
        if level is BumpLevel.MINOR and patch == 0:
            return current.release()
        if level is BumpLevel.MAJOR and minor == 0 and patch == 0:
            return current.release()
    if level is BumpLevel.MAJOR:
        return Version(major + 1, 0, 0)
    if level is BumpLevel.MINOR:
        return Version(major, minor + 1, 0)
    return Version(major, minor, patch + 1)


def _parse_label(prerelease: str) -> tuple[str, ...]:
    if not isinstance(prerelease, str) or not prerelease:
        raise SemverBumpError("prerelease label must be a non-empty string")
    label = tuple(prerelease.split("."))
    try:
        _check_identifiers(label, _PRE_ID_RE, "prerelease")
    except SemverBumpError:
        raise SemverBumpError(f"invalid prerelease label: {prerelease!r}") from None
    return label


def next_version(
    current: str | Version,
    titles: Sequence[str],
    prerelease: str | None = None,
) -> BumpResult:
    """Compute the version that follows ``current`` given commit ``titles``.

    ``titles`` must be a sequence of strings (a bare string is rejected).
    ``prerelease`` optionally names a label such as ``"rc"`` or ``"beta"``.
    """
    version = current if isinstance(current, Version) else Version.parse(current)
    if isinstance(titles, (str, bytes)) or not isinstance(titles, Sequence):
        raise SemverBumpError("titles must be a sequence of strings")
    label = _parse_label(prerelease) if prerelease is not None else None

    commits = [classify_commit(title) for title in titles]
    level = max((commit.level for commit in commits), default=BumpLevel.NONE)
    breaking = tuple(title for title, commit in zip(titles, commits) if commit.breaking)
    if level is BumpLevel.NONE:
        return BumpResult(version, version, level, breaking)

    release = _bump_release(version, level)
    if label is None:
        return BumpResult(version, release, level, breaking)

    counter = 1
    pre = version.prerelease
    if version.release() == release and pre[:-1] == label and pre[-1].isdigit():
        counter = int(pre[-1]) + 1
    candidate = Version(release.major, release.minor, release.patch, label + (str(counter),))
    if not version < candidate:
        raise SemverBumpError(
            f"prerelease {str(candidate)!r} would not sort above {str(version)!r}"
        )
    return BumpResult(version, candidate, level, breaking)
