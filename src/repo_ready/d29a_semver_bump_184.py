"""Compute the next SemVer 2.0.0 version from conventional commit messages.

:func:`next_version` takes a current version (``str`` or :class:`SemVer`) and
an iterable of commit messages.  Each message is parsed with
:func:`parse_commit_message` and mapped to a :class:`BumpLevel`:

- a breaking change (``type!:`` or a ``BREAKING CHANGE:`` /
  ``BREAKING-CHANGE:`` footer) bumps the major version;
- ``feat`` bumps the minor version;
- ``fix``, ``perf`` and ``revert`` bump the patch version;
- any other type (``docs``, ``chore``, ...) does not change the version.

The highest level across all messages wins, so the result does not depend on
the order of the messages.  Build metadata (``+...``) is ignored.

Prerelease handling:

- Without ``prerelease``, the result is a release.  If the current version is a
  prerelease and the level is ``PATCH``, the release is the current core
  (``1.2.0-rc.1`` + ``fix`` gives ``1.2.0``).
- With ``prerelease="rc"``, the result is ``<core>-rc.1``.  If the current
  version is already ``<core>-rc.N`` and the computed core is the same, with the
  same tag, it becomes ``<core>-rc.N+1``.  A minor or major bump moves to the
  next core (``1.3.0-rc.1`` + ``feat`` gives ``1.4.0-rc.1``).

Malformed input raises :class:`TypeError` for wrong types and
:class:`ValueError` for wrong values.  Only the Python standard library is used.
"""

from __future__ import annotations

import enum
import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "BumpLevel",
    "ConventionalCommit",
    "SemVer",
    "commit_bump_level",
    "next_version",
    "parse_commit_message",
    "parse_version",
]

_NUMERIC_OR_ALNUM_ID = r"(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_SEMVER_RE = re.compile(
    r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)"
    r"(?:-(" + _NUMERIC_OR_ALNUM_ID + r"(?:\." + _NUMERIC_OR_ALNUM_ID + r")*))?"
    r"(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?"
)
_PRE_ID_RE = re.compile(_NUMERIC_OR_ALNUM_ID)
_PRE_TAG_RE = re.compile(r"[0-9A-Za-z-]+")
_TITLE_RE = re.compile(
    r"(?P<type>[A-Za-z]+)(?:\((?P<scope>[^()\r\n]+)\))?(?P<breaking>!)?: (?P<description>\S.*)"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE:", re.MULTILINE)


class BumpLevel(enum.IntEnum):
    """Size of a version bump; larger values win when combining commits."""

    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


@dataclass(frozen=True)
class SemVer:
    """A SemVer 2.0.0 version.  ``prerelease`` is a tuple of identifiers."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name, value in (("major", self.major), ("minor", self.minor), ("patch", self.patch)):
            if type(value) is not int:
                raise TypeError(f"{name} must be an int, not {type(value).__name__}")
            if value < 0:
                raise ValueError(f"{name} must be >= 0, got {value}")
        if type(self.prerelease) is not tuple:
            raise TypeError("prerelease must be a tuple of str")
        for ident in self.prerelease:
            if type(ident) is not str or not _PRE_ID_RE.fullmatch(ident):
                raise ValueError(f"invalid prerelease identifier: {ident!r}")

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        return text

    def bumped(self, level: BumpLevel) -> SemVer:
        """Return the release core bumped by ``level`` (prerelease dropped)."""
        if level is BumpLevel.MAJOR:
            return SemVer(self.major + 1, 0, 0)
        if level is BumpLevel.MINOR:
            return SemVer(self.major, self.minor + 1, 0)
        if level is BumpLevel.PATCH:
            return SemVer(self.major, self.minor, self.patch + 1)
        return SemVer(self.major, self.minor, self.patch)


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed conventional commit header plus its breaking-change flag."""

    type: str
    description: str
    scope: str | None = None
    breaking: bool = False


def parse_version(text: str) -> SemVer:
    """Parse a strict SemVer 2.0.0 string such as ``"1.2.3-rc.1+build.5"``."""
    if type(text) is not str:
        raise TypeError(f"version must be a str, not {type(text).__name__}")
    match = _SEMVER_RE.fullmatch(text)
    if match is None:
        raise ValueError(f"not a valid SemVer 2.0.0 version: {text!r}")
    major, minor, patch, pre = match.groups()
    prerelease = tuple(pre.split(".")) if pre else ()
    return SemVer(int(major), int(minor), int(patch), prerelease)


def parse_commit_message(message: str) -> ConventionalCommit:
    """Parse the first line of a conventional commit message.

    The body (after the first line) is only scanned for a ``BREAKING CHANGE:``
    or ``BREAKING-CHANGE:`` footer.  The type is lower-cased.
    """
    if type(message) is not str:
        raise TypeError(f"commit message must be a str, not {type(message).__name__}")
    stripped = message.lstrip()
    if not stripped:
        raise ValueError("commit message is empty")
    lines = stripped.splitlines()
    title = lines[0].rstrip()
    match = _TITLE_RE.fullmatch(title)
    if match is None:
        raise ValueError(f"malformed conventional commit title: {title!r}")
    body = "\n".join(lines[1:])
    breaking = bool(match.group("breaking")) or bool(_BREAKING_FOOTER_RE.search(body))
    return ConventionalCommit(
        type=match.group("type").lower(),
        description=match.group("description"),
        scope=match.group("scope"),
        breaking=breaking,
    )


_BUMP_BY_TYPE = {
    "feat": BumpLevel.MINOR,
    "fix": BumpLevel.PATCH,
    "perf": BumpLevel.PATCH,
    "revert": BumpLevel.PATCH,
}


def commit_bump_level(commit: ConventionalCommit) -> BumpLevel:
    """Return the version bump implied by a parsed commit."""
    if type(commit) is not ConventionalCommit:
        raise TypeError(f"commit must be a ConventionalCommit, not {type(commit).__name__}")
    if commit.breaking:
        return BumpLevel.MAJOR
    return _BUMP_BY_TYPE.get(commit.type, BumpLevel.NONE)


def _validate_tag(tag: str) -> str:
    if type(tag) is not str:
        raise TypeError(f"prerelease must be a str, not {type(tag).__name__}")
    if not _PRE_TAG_RE.fullmatch(tag) or tag.isdigit():
        raise ValueError(f"invalid prerelease tag: {tag!r}")
    return tag


def next_version(
    current: str | SemVer,
    messages: Iterable[str],
    *,
    prerelease: str | None = None,
) -> SemVer:
    """Return the next version implied by ``messages``.

    ``current`` is a SemVer string or :class:`SemVer`.  ``messages`` is an
    iterable of commit messages; a single ``str`` is rejected.  If no message
    implies a bump, ``current`` is returned unchanged.  ``prerelease`` is an
    optional tag (for example ``"rc"``) for the result.
    """
    base = current if type(current) is SemVer else parse_version(current)
    if isinstance(messages, (str, bytes)):
        raise TypeError("messages must be an iterable of str, not a single string")
    try:
        iterator = iter(messages)
    except TypeError:
        raise TypeError("messages must be an iterable of str") from None

    level = BumpLevel.NONE
    for message in iterator:
        level = max(level, commit_bump_level(parse_commit_message(message)))

    tag = None if prerelease is None else _validate_tag(prerelease)
    if level is BumpLevel.NONE:
        return base

    if base.prerelease and level is BumpLevel.PATCH:
        target = SemVer(base.major, base.minor, base.patch)
    else:
        target = base.bumped(level)
    if tag is None:
        return target

    if base.prerelease and base.prerelease[0] == tag and (base.major, base.minor, base.patch) == (
        target.major,
        target.minor,
        target.patch,
    ):
        last = base.prerelease[-1]
        counter = int(last) + 1 if len(base.prerelease) == 2 and last.isdigit() else 1
    else:
        counter = 1
    return SemVer(target.major, target.minor, target.patch, (tag, str(counter)))
