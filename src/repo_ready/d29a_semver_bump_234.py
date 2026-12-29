"""Compute next SemVer 2.0.0 versions from conventional commit messages.

Commit mapping (conventional commits):

- ``<type>!:`` or a ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footer -> major
- ``feat`` -> minor
- ``fix`` and ``perf`` -> patch
- any other valid type (``docs``, ``chore``, ...) -> no release

:func:`next_version` applies the highest bump found.  An optional prerelease
identifier (for example ``"rc"``) produces ``X.Y.Z-rc.N`` versions; when the
current version is already a prerelease of the same core, its counter is
incremented, and when called without a prerelease identifier a pending
prerelease is finalised to its core version.

Malformed versions, non-conventional titles and invalid prerelease identifiers
raise :class:`ValueError`; wrong argument types raise :class:`TypeError`.
Only the Python standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum

__all__ = [
    "BumpLevel",
    "ConventionalCommit",
    "SemVer",
    "compare_versions",
    "determine_bump",
    "next_version",
    "parse_commit",
    "parse_version",
]

_PRE_ID = r"(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_BUILD_ID = r"[0-9A-Za-z-]+"
_VERSION_RE = re.compile(
    rf"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)"
    rf"(?:-({_PRE_ID}(?:\.{_PRE_ID})*))?"
    rf"(?:\+({_BUILD_ID}(?:\.{_BUILD_ID})*))?"
)
_IDENT_RE = re.compile(r"[0-9A-Za-z-]+")
_TITLE_RE = re.compile(
    r"(?P<type>[A-Za-z]+)(?:\((?P<scope>[^()\r\n]+)\))?(?P<bang>!)?: (?P<desc>\S.*)"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE:", re.MULTILINE)


class BumpLevel(Enum):
    """Release size implied by a set of commits, ordered none < patch < minor < major."""

    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


_TYPE_BUMPS = {"feat": BumpLevel.MINOR, "fix": BumpLevel.PATCH, "perf": BumpLevel.PATCH}


@dataclass(frozen=True)
class SemVer:
    """A validated SemVer 2.0.0 version.

    ``prerelease`` holds numeric identifiers as ``int`` and alphanumeric ones
    as ``str``; ``build`` holds build metadata strings.
    """

    major: int
    minor: int
    patch: int
    prerelease: tuple[int | str, ...] = ()
    build: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("major", "minor", "patch"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be an int, got {type(value).__name__}")
            if value < 0:
                raise ValueError(f"{name} must be non-negative, got {value}")
        if not isinstance(self.prerelease, tuple):
            raise TypeError("prerelease must be a tuple")
        for ident in self.prerelease:
            if isinstance(ident, bool) or not isinstance(ident, (int, str)):
                raise TypeError("prerelease identifiers must be int or str")
            if isinstance(ident, int):
                if ident < 0:
                    raise ValueError(f"numeric prerelease identifier must be >= 0, got {ident}")
            elif not _IDENT_RE.fullmatch(ident) or ident.isdigit():
                raise ValueError(f"invalid alphanumeric prerelease identifier: {ident!r}")
        if not isinstance(self.build, tuple):
            raise TypeError("build must be a tuple")
        for ident in self.build:
            if not isinstance(ident, str):
                raise TypeError("build identifiers must be str")
            if not _IDENT_RE.fullmatch(ident):
                raise ValueError(f"invalid build identifier: {ident!r}")

    @property
    def core(self) -> tuple[int, int, int]:
        return (self.major, self.minor, self.patch)

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(str(ident) for ident in self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed conventional commit title (type lower-cased)."""

    type: str
    scope: str | None
    description: str
    breaking: bool

    @property
    def bump(self) -> BumpLevel:
        if self.breaking:
            return BumpLevel.MAJOR
        return _TYPE_BUMPS.get(self.type, BumpLevel.NONE)


def parse_version(text: str) -> SemVer:
    """Parse a SemVer 2.0.0 string such as ``"1.2.3-rc.1+build.5"``."""
    if not isinstance(text, str):
        raise TypeError(f"version must be a str, got {type(text).__name__}")
    match = _VERSION_RE.fullmatch(text.strip())
    if match is None or text != text.strip():
        raise ValueError(f"invalid SemVer version: {text!r}")
    pre_text, build_text = match.group(4), match.group(5)
    prerelease: tuple[int | str, ...] = ()
    if pre_text is not None:
        prerelease = tuple(
            int(ident) if ident.isdigit() else ident for ident in pre_text.split(".")
        )
    build = tuple(build_text.split(".")) if build_text is not None else ()
    return SemVer(
        int(match.group(1)),
        int(match.group(2)),
        int(match.group(3)),
        prerelease,
        build,
    )


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a conventional commit message; only the first line and footers matter."""
    if not isinstance(message, str):
        raise TypeError(f"commit message must be a str, got {type(message).__name__}")
    lines = message.splitlines()
    title = lines[0].strip() if lines else ""
    match = _TITLE_RE.fullmatch(title)
    if match is None or not match.group("desc").strip():
        raise ValueError(f"not a conventional commit title: {title!r}")
    breaking = match.group("bang") is not None or bool(_BREAKING_FOOTER_RE.search(message))
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=match.group("scope"),
        description=match.group("desc").strip(),
        breaking=breaking,
    )


def determine_bump(commits: Iterable[ConventionalCommit]) -> BumpLevel:
    """Return the highest bump among ``commits``; empty input gives ``BumpLevel.NONE``."""
    level = BumpLevel.NONE
    for commit in commits:
        if not isinstance(commit, ConventionalCommit):
            raise TypeError(f"expected ConventionalCommit, got {type(commit).__name__}")
        if commit.bump.value > level.value:
            level = commit.bump
    return level


def compare_versions(left: SemVer, right: SemVer) -> int:
    """Return -1, 0 or 1 by SemVer precedence (build metadata is ignored)."""
    for name, value in (("left", left), ("right", right)):
        if not isinstance(value, SemVer):
            raise TypeError(f"{name} must be a SemVer, got {type(value).__name__}")
    left_key = _precedence_key(left)
    right_key = _precedence_key(right)
    if left_key < right_key:
        return -1
    if left_key > right_key:
        return 1
    return 0


def _precedence_key(version: SemVer) -> tuple:
    if not version.prerelease:
        return (version.core, 1, ())
    idents = tuple((0, ident) if isinstance(ident, int) else (1, ident) for ident in version.prerelease)
    return (version.core, 0, idents)


def next_version(
    current: SemVer | str,
    messages: Iterable[str],
    *,
    prerelease: str | None = None,
) -> SemVer:
    """Return the next version after ``current`` for the given commit messages.

    - With no releasable commits the core stays the same.
    - If ``current`` is a prerelease, its core is kept (it names the release
      already in progress); otherwise the core is bumped by the highest level.
    - ``prerelease=None`` on a prerelease finalises it (``1.2.0-rc.3`` -> ``1.2.0``).
    - ``prerelease="rc"`` yields ``<core>-rc.1``, or ``-rc.<n+1>`` when ``current``
      is already ``<core>-rc.<n>``.
    """
    version = parse_version(current) if isinstance(current, str) else current
    if not isinstance(version, SemVer):
        raise TypeError(f"current must be a SemVer or str, got {type(current).__name__}")
    if prerelease is not None:
        if not isinstance(prerelease, str):
            raise TypeError("prerelease must be a str or None")
        if not _IDENT_RE.fullmatch(prerelease) or prerelease.isdigit():
            raise ValueError(f"invalid prerelease identifier: {prerelease!r}")

    level = determine_bump(parse_commit(message) for message in _as_messages(messages))
    major, minor, patch = version.core
    if not version.prerelease and level is not BumpLevel.NONE:
        if level is BumpLevel.MAJOR:
            major, minor, patch = major + 1, 0, 0
        elif level is BumpLevel.MINOR:
            minor, patch = minor + 1, 0
        else:
            patch += 1
    core = (major, minor, patch)

    if prerelease is None:
        return SemVer(*core)

    counter = 1
    if (
        version.core == core
        and len(version.prerelease) == 2
        and version.prerelease[0] == prerelease
        and isinstance(version.prerelease[1], int)
    ):
        counter = version.prerelease[1] + 1
    return SemVer(*core, prerelease=(prerelease, counter))


def _as_messages(messages: Iterable[str]) -> list[str]:
    if isinstance(messages, str):
        raise TypeError("messages must be an iterable of str, not a single str")
    items = list(messages)
    for item in items:
        if not isinstance(item, str):
            raise TypeError(f"commit message must be a str, got {type(item).__name__}")
    return items
