"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Pure standard library. The public API is:

- :class:`Version`: an immutable, validated SemVer 2.0.0 version with
  precedence ordering (build metadata is ignored for ordering and equality).
- :func:`parse_version`: strict parser for ``MAJOR.MINOR.PATCH[-pre][+build]``.
- :func:`parse_commit_title`: strict parser for conventional commit titles
  ``type[(scope)][!]: description``.
- :func:`bump_level`: the highest :class:`BumpLevel` implied by a set of titles,
  or ``None`` when no title is releasable.
- :func:`bump_version`: apply a bump level to a version, optionally starting or
  advancing a pre-release line.
- :func:`next_version`: convenience wrapper combining the two.

Bump rules:

- ``!`` after the type/scope (a breaking change) bumps MAJOR, whatever the type.
- ``feat`` bumps MINOR.
- ``fix`` and ``perf`` bump PATCH.
- Other types (``docs``, ``chore``, ``ci``, ...) are valid but do not release.

Pre-release handling follows the usual SemVer semantics. Bumping a pre-release
such as ``1.2.3-rc.1`` drops the pre-release part when the target core version
is already the one being prepared (``1.2.3`` for a patch bump, ``1.3.0`` for a
minor bump from ``1.2.0-rc.1``, ``2.0.0`` for a major bump from ``1.0.0-rc.1``).
Otherwise the core is bumped as for a release version.

Errors are raised as :class:`SemverBumpError` (a :class:`ValueError`) for
wrong values and :class:`TypeError` for wrong types. Input is never silently
skipped: a malformed title or version is always an error.
"""

from __future__ import annotations

import enum
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Optional, Union

__all__ = [
    "BumpLevel",
    "CommitTitleError",
    "ConventionalCommit",
    "SemverBumpError",
    "Version",
    "bump_level",
    "bump_version",
    "next_version",
    "parse_commit_title",
    "parse_version",
]


class SemverBumpError(ValueError):
    """Raised when a version, prerelease label or commit title is malformed."""


class CommitTitleError(SemverBumpError):
    """Raised when a conventional commit title is malformed."""


class BumpLevel(enum.Enum):
    """The kind of SemVer increment implied by a change."""

    PATCH = "patch"
    MINOR = "minor"
    MAJOR = "major"

    @property
    def rank(self) -> int:
        return _RANK[self]


_RANK = {BumpLevel.PATCH: 1, BumpLevel.MINOR: 2, BumpLevel.MAJOR: 3}

# Commit types that release, mapped to their bump level. Breaking changes
# (``!``) always bump MAJOR regardless of type.
_TYPE_BUMPS = {"feat": BumpLevel.MINOR, "fix": BumpLevel.PATCH, "perf": BumpLevel.PATCH}

_IDENT = r"(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_VERSION_RE = re.compile(
    r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)"
    rf"(?:-({_IDENT}(?:\.{_IDENT})*))?"
    r"(?:\+([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?"
)
# A caller-supplied pre-release label: dot-separated identifiers, each with at
# least one non-digit character, so it can never be confused with a counter.
_LABEL_RE = re.compile(r"[0-9A-Za-z-]*[A-Za-z-][0-9A-Za-z-]*(?:\.[0-9A-Za-z-]*[A-Za-z-][0-9A-Za-z-]*)*")
_TITLE_RE = re.compile(
    r"(?P<type>[A-Za-z]+)"
    r"(?:\((?P<scope>[^()]+)\))?"
    r"(?P<bang>!)?"
    r": (?P<description>.+)"
)


def _is_numeric(identifier: str) -> bool:
    return identifier.isdigit() and identifier.isascii()


def _check_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    if value < 0:
        raise SemverBumpError(f"{name} must be >= 0, got {value}")
    return value


def _to_int(text: str) -> int:
    try:
        return int(text)
    except ValueError as exc:  # e.g. more digits than Python's int-str limit
        raise SemverBumpError(f"version component is too large: {exc}") from None


@dataclass(frozen=True)
class Version:
    """An immutable SemVer 2.0.0 version.

    ``prerelease`` is a tuple of identifier strings (empty for a release) and
    ``build`` a tuple of build-metadata strings. Build metadata is ignored for
    equality and ordering, as the SemVer spec requires.
    """

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = field(default=(), compare=False)

    def __post_init__(self) -> None:
        _check_int("major", self.major)
        _check_int("minor", self.minor)
        _check_int("patch", self.patch)
        if not isinstance(self.prerelease, tuple):
            raise TypeError("prerelease must be a tuple of str")
        if not isinstance(self.build, tuple):
            raise TypeError("build must be a tuple of str")
        for ident in self.prerelease:
            if not isinstance(ident, str):
                raise TypeError("prerelease identifiers must be str")
            if not re.fullmatch(_IDENT, ident):
                raise SemverBumpError(f"invalid prerelease identifier: {ident!r}")
        for ident in self.build:
            if not isinstance(ident, str):
                raise TypeError("build identifiers must be str")
            if not re.fullmatch(r"[0-9A-Za-z-]+", ident):
                raise SemverBumpError(f"invalid build identifier: {ident!r}")

    @property
    def core(self) -> tuple[int, int, int]:
        return (self.major, self.minor, self.patch)

    @property
    def is_prerelease(self) -> bool:
        return bool(self.prerelease)

    def _key(self) -> tuple:
        if not self.prerelease:
            pre_key: tuple = (1, ())
        else:
            idents = tuple(
                (0, int(i), "") if _is_numeric(i) else (1, 0, i) for i in self.prerelease
            )
            pre_key = (0, idents)
        return (self.major, self.minor, self.patch, pre_key)

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key() < other._key()

    def __le__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key() <= other._key()

    def __gt__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key() > other._key()

    def __ge__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key() >= other._key()

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text


def parse_version(text: object) -> Version:
    """Parse a strict SemVer 2.0.0 string into a :class:`Version`."""
    if not isinstance(text, str):
        raise TypeError(f"version must be a str, not {type(text).__name__}")
    match = _VERSION_RE.fullmatch(text)
    if match is None:
        raise SemverBumpError(f"not a SemVer 2.0.0 version: {text!r}")
    major, minor, patch = (_to_int(part) for part in match.group(1, 2, 3))
    pre_text, build_text = match.group(4), match.group(5)
    prerelease = tuple(pre_text.split(".")) if pre_text else ()
    build = tuple(build_text.split(".")) if build_text else ()
    return Version(major, minor, patch, prerelease, build)


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed conventional commit title."""

    type: str
    scope: Optional[str]
    breaking: bool
    description: str

    @property
    def bump(self) -> Optional[BumpLevel]:
        if self.breaking:
            return BumpLevel.MAJOR
        return _TYPE_BUMPS.get(self.type)


def _has_control_char(text: str) -> bool:
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in text)


def parse_commit_title(title: object) -> ConventionalCommit:
    """Parse a single-line conventional commit title.

    Accepts ``type: description``, ``type(scope): description`` and
    ``type!: description`` / ``type(scope)!: description``. The type is
    case-insensitive and stored lowercase. Titles with surrounding whitespace,
    control characters (including newlines), an empty scope or description are
    rejected.
    """
    if not isinstance(title, str):
        raise TypeError(f"commit title must be a str, not {type(title).__name__}")
    if not title:
        raise CommitTitleError("commit title is empty")
    if _has_control_char(title):
        raise CommitTitleError(f"commit title must be a single line: {title!r}")
    if title != title.strip():
        raise CommitTitleError(f"commit title has surrounding whitespace: {title!r}")
    match = _TITLE_RE.fullmatch(title)
    if match is None:
        raise CommitTitleError(f"not a conventional commit title: {title!r}")
    scope = match.group("scope")
    if scope is not None and (not scope.strip() or scope != scope.strip()):
        raise CommitTitleError(f"invalid commit scope in title: {title!r}")
    description = match.group("description")
    if not description.strip() or description != description.strip():
        raise CommitTitleError(f"invalid commit description in title: {title!r}")
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope,
        breaking=match.group("bang") is not None,
        description=description,
    )


def _collect_titles(titles: object) -> list[str]:
    if isinstance(titles, (str, bytes)) or not isinstance(titles, Iterable):
        raise TypeError("titles must be an iterable of str, not a single string")
    return list(titles)


def bump_level(titles: Iterable[str]) -> Optional[BumpLevel]:
    """Return the highest bump implied by ``titles``, or ``None`` if none release.

    Every title is parsed, so a malformed title is an error even when another
    title would already set the level. The result does not depend on order.
    """
    highest: Optional[BumpLevel] = None
    for title in _collect_titles(titles):
        level = parse_commit_title(title).bump
        if level is not None and (highest is None or level.rank > highest.rank):
            highest = level
    return highest


def _check_label(label: object) -> tuple[str, ...]:
    if not isinstance(label, str):
        raise TypeError(f"prerelease label must be a str, not {type(label).__name__}")
    if not _LABEL_RE.fullmatch(label):
        raise SemverBumpError(f"invalid prerelease label: {label!r}")
    return tuple(label.split("."))


def _bumped_core(current: Version, level: BumpLevel) -> tuple[int, int, int]:
    major, minor, patch = current.core
    if current.is_prerelease:
        # The pre-release line is already the next version for its core.
        if level is BumpLevel.MAJOR:
            if minor == 0 and patch == 0:
                return (major, 0, 0)
            return (major + 1, 0, 0)
        if level is BumpLevel.MINOR:
            if patch == 0:
                return (major, minor, 0)
            return (major, minor + 1, 0)
        return (major, minor, patch)
    if level is BumpLevel.MAJOR:
        return (major + 1, 0, 0)
    if level is BumpLevel.MINOR:
        return (major, minor + 1, 0)
    return (major, minor, patch + 1)


def bump_version(
    current: Union[str, Version],
    level: Optional[BumpLevel],
    *,
    prerelease: Optional[str] = None,
) -> Version:
    """Apply ``level`` to ``current`` and return the new :class:`Version`.

    ``level=None`` means nothing releasable happened: ``current`` is returned
    unchanged. With ``prerelease`` (e.g. ``"rc"``) the result is
    ``<core>-rc.N``; when ``current`` is already ``<core>-rc.M`` for the same
    core, N is M + 1. Build metadata is dropped from bumped versions.
    """
    if isinstance(current, str):
        version = parse_version(current)
    elif isinstance(current, Version):
        version = current
    else:
        raise TypeError(f"current must be a str or Version, not {type(current).__name__}")
    if level is not None and not isinstance(level, BumpLevel):
        raise TypeError(f"level must be a BumpLevel or None, not {type(level).__name__}")
    label = None if prerelease is None else _check_label(prerelease)
    if level is None:
        return version

    core = _bumped_core(version, level)
    if label is None:
        return Version(*core)
    counter = 1
    if (
        version.is_prerelease
        and version.core == core
        and version.prerelease[:-1] == label
        and _is_numeric(version.prerelease[-1])
    ):
        counter = _to_int(version.prerelease[-1]) + 1
    return Version(*core, prerelease=label + (str(counter),))


def next_version(
    current: Union[str, Version],
    titles: Iterable[str],
    *,
    prerelease: Optional[str] = None,
) -> Version:
    """Return the version after applying the bump implied by ``titles``.

    Empty input, or input with no releasable titles, returns ``current``
    unchanged (build metadata included).
    """
    if isinstance(current, str):
        version = parse_version(current)
    elif isinstance(current, Version):
        version = current
    else:
        raise TypeError(f"current must be a str or Version, not {type(current).__name__}")
    level = bump_level(titles)
    return bump_version(version, level, prerelease=prerelease)
