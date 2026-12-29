"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Pure standard library (variant d29a-034).

- :func:`parse_version` parses a strict ``MAJOR.MINOR.PATCH[-PRERELEASE]``
  string into a :class:`Version`.  Build metadata (``+...``) is rejected.
- :func:`parse_commit_title` parses ``type[(scope)][!]: description`` into a
  :class:`ParsedCommit` and classifies its release level.  A ``!`` marker or a
  ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footer in the body makes the
  commit breaking (``major``).  ``feat`` gives ``minor``; ``fix`` and ``perf``
  give ``patch``; any other well-formed type gives no release (``None``).
- :func:`release_level` returns the highest level across commits.
- :func:`next_version` combines the current version with commits and an
  optional pre-release channel.  It returns ``None`` when no commit is
  releasable.

Rules for :func:`next_version`:

- Stable release from a stable version: bump the core by the release level.
- Stable release from a pre-release: promote the pre-release core unchanged.
- Pre-release ``channel`` from a stable version: bump the core by the level,
  then append ``channel.1``.
- Pre-release ``channel`` from a pre-release: keep the core.  The same channel
  with a numeric suffix increments it (``rc.1`` -> ``rc.2``); another channel
  starts at ``channel.1``.

Inputs are validated strictly: a wrong type raises :class:`TypeError`, and a
malformed string raises :class:`ValueError`.  Only ``None`` means "not given".
Results do not depend on the order of commits.
"""

from __future__ import annotations

import functools
import re
from dataclasses import dataclass

__all__ = [
    "Commit",
    "MAJOR",
    "MINOR",
    "PATCH",
    "ParsedCommit",
    "Version",
    "next_version",
    "parse_commit_title",
    "parse_version",
    "release_level",
]

#: Release levels, from highest to lowest.
MAJOR = "major"
MINOR = "minor"
PATCH = "patch"

_LEVEL_RANK = {None: 0, PATCH: 1, MINOR: 2, MAJOR: 3}
_TYPE_LEVEL = {"feat": MINOR, "fix": PATCH, "perf": PATCH}

_NUMERIC_RE = r"0|[1-9][0-9]*"
_IDENTIFIER_RE = re.compile(r"[0-9A-Za-z-]+")
_NUMERIC_IDENTIFIER_RE = re.compile(_NUMERIC_RE)
_VERSION_RE = re.compile(
    r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)"
    r"(?:-([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?"
)
_TITLE_RE = re.compile(
    r"([A-Za-z][A-Za-z0-9-]*)"  # type
    r"(?:\(([^()\r\n]+)\))?"  # optional scope
    r"(!)?"  # optional breaking marker
    r": "
    r"([^\r\n]*)"  # description
)
_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE:", re.MULTILINE)


def _check_int(name: str, value: object) -> None:
    if type(value) is not int:
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")


def _check_identifier(identifier: object) -> None:
    if type(identifier) is not str:
        raise TypeError(f"prerelease identifier must be a str, not {type(identifier).__name__}")
    if _IDENTIFIER_RE.fullmatch(identifier) is None:
        raise ValueError(f"invalid prerelease identifier: {identifier!r}")
    if identifier.isdigit() and _NUMERIC_IDENTIFIER_RE.fullmatch(identifier) is None:
        raise ValueError(f"numeric prerelease identifier has a leading zero: {identifier!r}")


def _identifier_key(identifier: str) -> tuple[int, int, str]:
    # Numeric identifiers sort below alphanumeric ones and compare as integers.
    if identifier.isdigit():
        return (0, int(identifier), "")
    return (1, 0, identifier)


@functools.total_ordering
@dataclass(frozen=True)
class Version:
    """A SemVer 2.0.0 version without build metadata."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _check_int("major", self.major)
        _check_int("minor", self.minor)
        _check_int("patch", self.patch)
        if type(self.prerelease) is not tuple:
            raise TypeError(
                f"prerelease must be a tuple of str, not {type(self.prerelease).__name__}"
            )
        for identifier in self.prerelease:
            _check_identifier(identifier)

    def core(self) -> tuple[int, int, int]:
        return (self.major, self.minor, self.patch)

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        return text

    def _key(self) -> tuple:
        pre_flag = 0 if self.prerelease else 1  # a release sorts above its pre-releases
        return (
            self.major,
            self.minor,
            self.patch,
            pre_flag,
            tuple(_identifier_key(identifier) for identifier in self.prerelease),
        )

    def __lt__(self, other: object) -> bool:
        if type(other) is not Version:
            return NotImplemented
        return self._key() < other._key()


def parse_version(text: str) -> Version:
    """Parse ``MAJOR.MINOR.PATCH[-PRERELEASE]``.  Leading ``v`` is not accepted."""
    if type(text) is not str:
        raise TypeError(f"version must be a str, not {type(text).__name__}")
    match = _VERSION_RE.fullmatch(text)
    if match is None:
        raise ValueError(f"not a SemVer 2.0.0 version: {text!r}")
    major, minor, patch, pre = match.groups()
    prerelease: tuple[str, ...] = ()
    if pre is not None:
        prerelease = tuple(pre.split("."))
        for identifier in prerelease:
            _check_identifier(identifier)
    return Version(int(major), int(minor), int(patch), prerelease)


@dataclass(frozen=True)
class Commit:
    """A commit with a conventional ``title`` and an optional message ``body``."""

    title: str
    body: str = ""

    def __post_init__(self) -> None:
        if type(self.title) is not str:
            raise TypeError(f"title must be a str, not {type(self.title).__name__}")
        if type(self.body) is not str:
            raise TypeError(f"body must be a str, not {type(self.body).__name__}")


@dataclass(frozen=True)
class ParsedCommit:
    """A conventional commit title split into its parts."""

    type: str
    scope: str | None
    description: str
    breaking: bool
    level: str | None


def parse_commit_title(title: str, body: str = "") -> ParsedCommit:
    """Parse a conventional commit title and classify its release level."""
    if type(title) is not str:
        raise TypeError(f"title must be a str, not {type(title).__name__}")
    if type(body) is not str:
        raise TypeError(f"body must be a str, not {type(body).__name__}")
    match = _TITLE_RE.fullmatch(title)
    if match is None:
        raise ValueError(f"not a conventional commit title: {title!r}")
    commit_type, scope, bang, description = match.groups()
    if description == "" or description != description.strip():
        raise ValueError(f"commit description must be non-empty and unpadded: {title!r}")
    breaking = bang is not None or _FOOTER_RE.search(body) is not None
    level: str | None
    if breaking:
        level = MAJOR
    else:
        level = _TYPE_LEVEL.get(commit_type.lower())
    return ParsedCommit(commit_type, scope, description, breaking, level)


def _parse_item(item: object) -> ParsedCommit:
    if type(item) is str:
        return parse_commit_title(item)
    if type(item) is Commit:
        return parse_commit_title(item.title, item.body)
    raise TypeError(f"commit must be a str or Commit, not {type(item).__name__}")


def release_level(commits: list | tuple) -> str | None:
    """Return the highest release level among ``commits``, or ``None``."""
    if type(commits) not in (list, tuple):
        raise TypeError(f"commits must be a list or tuple, not {type(commits).__name__}")
    best: str | None = None
    for item in commits:
        level = _parse_item(item).level
        if _LEVEL_RANK[level] > _LEVEL_RANK[best]:
            best = level
    return best


def _bump_core(version: Version, level: str) -> tuple[int, int, int]:
    if level == MAJOR:
        return (version.major + 1, 0, 0)
    if level == MINOR:
        return (version.major, version.minor + 1, 0)
    return (version.major, version.minor, version.patch + 1)


def _channel_prerelease(current: Version, channel: str) -> tuple[str, ...]:
    if current.prerelease and current.prerelease[0] == channel:
        tail = current.prerelease[1:]
        if len(tail) == 1 and tail[0].isdigit():
            return (channel, str(int(tail[0]) + 1))
    return (channel, "1")


def next_version(
    current: Version | str,
    commits: list | tuple,
    prerelease: str | None = None,
) -> Version | None:
    """Return the next version for ``current`` given ``commits``.

    ``commits`` is a list or tuple of conventional titles (``str``) or
    :class:`Commit` objects.  ``prerelease`` is ``None`` for a stable release
    or one identifier (for example ``"rc"``) for a pre-release channel.
    Returns ``None`` when no commit is releasable.
    """
    if type(current) is str:
        current = parse_version(current)
    elif type(current) is not Version:
        raise TypeError(f"current must be a Version or str, not {type(current).__name__}")
    if prerelease is not None:
        _check_identifier(prerelease)
        if prerelease.isdigit():
            raise ValueError(f"prerelease channel must not be numeric: {prerelease!r}")
    level = release_level(commits)
    if level is None:
        return None

    if current.prerelease:
        core = current.core()
    else:
        core = _bump_core(current, level)

    if prerelease is None:
        return Version(*core)
    if current.prerelease:
        return Version(*core, prerelease=_channel_prerelease(current, prerelease))
    return Version(*core, prerelease=(prerelease, "1"))
