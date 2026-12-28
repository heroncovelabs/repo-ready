"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Pure standard library. Commit titles follow the Conventional Commits header
format ``type(scope)!: description``:

- ``feat`` requests a minor bump; ``fix`` and ``perf`` request a patch bump.
- A ``!`` before the colon marks a breaking change and requests a major bump.
- Any other well-formed type (``docs``, ``chore``, ...) requests no bump.

``next_version`` applies the strongest requested bump to the current version.
When the current version is a prerelease, its release line counts as already
bumped: ``1.2.0-rc.1`` plus a ``feat`` becomes ``1.2.0``, not ``1.3.0``.
Passing ``prerelease="rc"`` produces ``<target>-rc.N`` instead, continuing the
counter when the current version is already an ``rc`` of the same target.
Build metadata is never carried over. Every invalid input raises
``SemverBumpError``.
"""

from __future__ import annotations

import enum
import re
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "Bump",
    "SemverBumpError",
    "Version",
    "classify_commit",
    "next_version",
    "parse_version",
    "required_bump",
    "sort_versions",
]

_NUMBER = r"0|[1-9][0-9]*"
_PRE_IDENT = r"(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_VERSION_RE = re.compile(
    rf"^(?P<major>{_NUMBER})\.(?P<minor>{_NUMBER})\.(?P<patch>{_NUMBER})"
    rf"(?:-(?P<pre>{_PRE_IDENT}(?:\.{_PRE_IDENT})*))?"
    r"(?:\+(?P<build>[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?\Z"
)
_PRE_IDENT_RE = re.compile(rf"^{_PRE_IDENT}\Z")
_BUILD_IDENT_RE = re.compile(r"^[0-9A-Za-z-]+\Z")
_LABEL_RE = re.compile(r"^[0-9]*[A-Za-z-][0-9A-Za-z-]*\Z")
_TITLE_RE = re.compile(r"^(?P<type>[A-Za-z]+)(?:\([^()\r\n]+\))?(?P<breaking>!)?: \S[^\r\n]*\Z")

_TYPE_BUMPS = {"feat": "MINOR", "fix": "PATCH", "perf": "PATCH"}


class SemverBumpError(ValueError):
    """Raised for malformed versions, commit titles or bump options."""


class Bump(enum.IntEnum):
    """Release bump levels, ordered from weakest to strongest."""

    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


@dataclass(frozen=True)
class Version:
    """A validated SemVer 2.0.0 version."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("major", "minor", "patch"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise SemverBumpError(f"{name} must be a non-negative integer, got {value!r}")
        _check_identifiers("prerelease", self.prerelease, _PRE_IDENT_RE)
        _check_identifiers("build", self.build, _BUILD_IDENT_RE)

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text

    @property
    def core(self) -> tuple[int, int, int]:
        return self.major, self.minor, self.patch

    def precedence_key(self) -> tuple:
        """Sort key implementing SemVer 2.0.0 precedence (build is ignored)."""
        pre = tuple((0, int(part), "") if part.isdigit() else (1, 0, part) for part in self.prerelease)
        return (*self.core, not self.prerelease, pre)


def _check_identifiers(field: str, parts: object, pattern: re.Pattern[str]) -> None:
    if not isinstance(parts, tuple):
        raise SemverBumpError(f"{field} must be a tuple of strings, got {parts!r}")
    for part in parts:
        if not isinstance(part, str) or not pattern.match(part):
            raise SemverBumpError(f"invalid {field} identifier {part!r}")


def parse_version(text: str) -> Version:
    """Parse a strict ``MAJOR.MINOR.PATCH[-pre][+build]`` string (no ``v`` prefix)."""
    if not isinstance(text, str):
        raise SemverBumpError(f"version must be a string, got {text!r}")
    match = _VERSION_RE.match(text)
    if match is None:
        raise SemverBumpError(f"not a SemVer 2.0.0 version: {text!r}")
    pre, build = match.group("pre"), match.group("build")
    return Version(
        int(match.group("major")),
        int(match.group("minor")),
        int(match.group("patch")),
        tuple(pre.split(".")) if pre else (),
        tuple(build.split(".")) if build else (),
    )


def sort_versions(versions: Iterable[Version]) -> list[Version]:
    """Sort by SemVer precedence; equal-precedence versions are ordered by text."""
    items = list(versions)
    for item in items:
        if not isinstance(item, Version):
            raise SemverBumpError(f"expected Version, got {item!r}")
    return sorted(items, key=lambda v: (v.precedence_key(), str(v)))


def classify_commit(title: str) -> Bump:
    """Return the bump requested by one conventional commit title."""
    if not isinstance(title, str):
        raise SemverBumpError(f"commit title must be a string, got {title!r}")
    match = _TITLE_RE.match(title)
    if match is None:
        raise SemverBumpError(f"not a conventional commit title: {title!r}")
    if match.group("breaking"):
        return Bump.MAJOR
    return Bump[_TYPE_BUMPS.get(match.group("type").lower(), "NONE")]


def required_bump(titles: Iterable[str]) -> Bump:
    """Return the strongest bump requested by ``titles`` (``NONE`` when empty)."""
    if isinstance(titles, (str, bytes)):
        raise SemverBumpError("titles must be an iterable of strings, not a single string")
    return max((classify_commit(title) for title in titles), default=Bump.NONE)


def _release_target(current: Version, bump: Bump) -> Version:
    major, minor, patch = current.core
    if current.prerelease:
        # The prerelease already sits on its release line; only escalate past it.
        already = Bump.MAJOR if minor == patch == 0 else Bump.MINOR if patch == 0 else Bump.PATCH
        if bump <= already:
            return Version(major, minor, patch)
    if bump is Bump.MAJOR:
        return Version(major + 1, 0, 0)
    if bump is Bump.MINOR:
        return Version(major, minor + 1, 0)
    return Version(major, minor, patch + 1)


def next_version(current: Version | str, titles: Iterable[str], prerelease: str | None = None) -> Version:
    """Return the version that follows ``current`` given the commit ``titles``.

    With no releasable commits the current version is returned unchanged.
    ``prerelease`` names a label such as ``"rc"``; the result is then
    ``<target>-<label>.N``. The result always has higher precedence than
    ``current``, otherwise ``SemverBumpError`` is raised.
    """
    if isinstance(current, str):
        current = parse_version(current)
    elif not isinstance(current, Version):
        raise SemverBumpError(f"current must be a Version or string, got {current!r}")
    if prerelease is not None and (not isinstance(prerelease, str) or not _LABEL_RE.match(prerelease)):
        raise SemverBumpError(f"invalid prerelease label {prerelease!r}")

    bump = required_bump(titles)
    if bump is Bump.NONE:
        return current

    target = _release_target(current, bump)
    if prerelease is not None:
        counter = 1
        pre = current.prerelease
        if target.core == current.core and len(pre) == 2 and pre[0] == prerelease and pre[1].isdigit():
            counter = int(pre[1]) + 1
        target = Version(*target.core, (prerelease, str(counter)))

    if target.precedence_key() <= current.precedence_key():
        raise SemverBumpError(f"next version {target} would not follow {current}")
    return target
