"""Compute the next SemVer 2.0.0 version from conventional commit messages.

Rules (stdlib only, fully deterministic):

- ``feat`` raises the release level to *minor*; ``fix`` and ``perf`` raise it
  to *patch*. Other conventional types (``docs``, ``chore``, ...) do not
  release. Any type is treated as breaking when the title has a ``!`` marker
  (``feat(api)!: ...``) or the body has a ``BREAKING CHANGE:`` /
  ``BREAKING-CHANGE:`` footer; breaking raises the level to *major*.
- The release level is the highest level over all commits; input order does
  not change the result.
- Without a prerelease tag the result is the release version. A stable
  ``current`` with no releasing commit is returned unchanged.
- With a prerelease tag (for example ``"rc"``) the result is ``X.Y.Z-rc.N``.
  If ``current`` is already a prerelease of the same tag on the same core
  version, ``N`` is incremented; otherwise ``N`` starts at 1.
- If ``current`` is a prerelease, its core already is the pending release:
  a commit level it already covers does not bump the core again
  (``1.2.0-rc.1`` + ``fix`` or ``feat`` -> ``1.2.0``; ``2.0.0-rc.1`` +
  ``feat!`` -> ``2.0.0``; ``1.2.1-rc.1`` + ``feat`` -> ``1.3.0``).
- Major bumps always increase the major number, including ``0.x`` versions.
- Build metadata of ``current`` is dropped from the result.

Malformed values raise :class:`SemverBumpError` (a ``ValueError``); values of
the wrong Python type raise ``TypeError``.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import IntEnum

__all__ = [
    "BumpKind",
    "BumpResult",
    "Commit",
    "ConventionalCommit",
    "MAX_BODY_LENGTH",
    "MAX_TITLE_LENGTH",
    "MAX_VERSION_LENGTH",
    "SemVer",
    "SemverBumpError",
    "compute_next_version",
    "parse_commit",
    "parse_conventional_title",
    "parse_version",
]

MAX_TITLE_LENGTH = 500
MAX_BODY_LENGTH = 20000
MAX_VERSION_LENGTH = 256

_IDENT = r"[0-9A-Za-z-]+"
_NUM = r"0|[1-9][0-9]*"
_PRE_ID = r"(?:%s|[0-9]*[A-Za-z-][0-9A-Za-z-]*)" % _NUM
_SEMVER_RE = re.compile(
    rf"(?P<major>{_NUM})\.(?P<minor>{_NUM})\.(?P<patch>{_NUM})"
    rf"(?:-(?P<pre>{_PRE_ID}(?:\.{_PRE_ID})*))?"
    rf"(?:\+(?P<build>{_IDENT}(?:\.{_IDENT})*))?"
)
_PRE_TAG_RE = re.compile(r"[A-Za-z][0-9A-Za-z-]*")
_TITLE_RE = re.compile(
    r"(?P<type>[A-Za-z]+)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?"
    r": (?P<desc>\S.*)"
)
_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE:[ \t]*\S", re.MULTILINE)
_CONTROL_RE = re.compile(r"[\x00-\x09\x0b-\x1f\x7f]")


class SemverBumpError(ValueError):
    """Raised for malformed versions, titles, or commit records."""


class BumpKind(IntEnum):
    """Release level; higher values dominate."""

    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


_TYPE_LEVELS = {"feat": BumpKind.MINOR, "fix": BumpKind.PATCH, "perf": BumpKind.PATCH}


def _check_ints(name: str, values: tuple[int, ...]) -> None:
    for value in values:
        if type(value) is not int:
            raise TypeError(f"{name} must be int, not {type(value).__name__}")
        if value < 0:
            raise SemverBumpError(f"{name} must be non-negative, got {value}")


@dataclass(frozen=True)
class SemVer:
    """A validated SemVer 2.0.0 version."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _check_ints("major", (self.major,))
        _check_ints("minor", (self.minor,))
        _check_ints("patch", (self.patch,))
        for name, idents in (("prerelease", self.prerelease), ("build", self.build)):
            if type(idents) is not tuple:
                raise TypeError(f"{name} must be a tuple of str")
            for ident in idents:
                if type(ident) is not str:
                    raise TypeError(f"{name} identifiers must be str")
        for ident in self.prerelease:
            if not re.fullmatch(_PRE_ID, ident):
                raise SemverBumpError(f"invalid prerelease identifier: {ident!r}")
        for ident in self.build:
            if not re.fullmatch(_IDENT, ident):
                raise SemverBumpError(f"invalid build identifier: {ident!r}")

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


def parse_version(text: str) -> SemVer:
    """Parse a strict SemVer 2.0.0 string such as ``"1.2.3-rc.1+build.5"``."""
    if type(text) is not str:
        raise TypeError(f"version must be str, not {type(text).__name__}")
    if not text or len(text) > MAX_VERSION_LENGTH:
        raise SemverBumpError(f"version must be 1..{MAX_VERSION_LENGTH} characters")
    match = _SEMVER_RE.fullmatch(text)
    if match is None:
        raise SemverBumpError(f"not a SemVer 2.0.0 version: {text!r}")
    pre = match.group("pre")
    build = match.group("build")
    return SemVer(
        int(match.group("major")),
        int(match.group("minor")),
        int(match.group("patch")),
        tuple(pre.split(".")) if pre else (),
        tuple(build.split(".")) if build else (),
    )


@dataclass(frozen=True)
class Commit:
    """A raw commit: a one-line title and an optional message body."""

    title: str
    body: str = ""

    def __post_init__(self) -> None:
        if type(self.title) is not str:
            raise TypeError(f"title must be str, not {type(self.title).__name__}")
        if type(self.body) is not str:
            raise TypeError(f"body must be str, not {type(self.body).__name__}")
        if not self.title.strip():
            raise SemverBumpError("commit title must not be empty")
        if len(self.title) > MAX_TITLE_LENGTH:
            raise SemverBumpError(f"commit title longer than {MAX_TITLE_LENGTH} characters")
        if len(self.body) > MAX_BODY_LENGTH:
            raise SemverBumpError(f"commit body longer than {MAX_BODY_LENGTH} characters")
        if _CONTROL_RE.search(self.title) or "\n" in self.title or "\r" in self.title:
            raise SemverBumpError("commit title must be a single line without control characters")
        if _CONTROL_RE.search(self.body.replace("\n", "").replace("\r", "")):
            raise SemverBumpError("commit body contains control characters")


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed conventional commit and the release level it requests."""

    type: str
    scope: str | None
    description: str
    breaking: bool
    bump: BumpKind


@dataclass(frozen=True)
class BumpResult:
    """Outcome of :func:`compute_next_version`."""

    previous: SemVer
    version: SemVer
    bump: BumpKind
    commits: tuple[ConventionalCommit, ...] = field(default=())


def parse_commit(commit: Commit) -> ConventionalCommit:
    """Parse a :class:`Commit` into a :class:`ConventionalCommit`."""
    if type(commit) is not Commit:
        raise TypeError(f"commit must be Commit, not {type(commit).__name__}")
    match = _TITLE_RE.fullmatch(commit.title)
    if match is None:
        raise SemverBumpError(f"not a conventional commit title: {commit.title!r}")
    scope = match.group("scope")
    if scope is not None and not scope.strip():
        raise SemverBumpError("conventional commit scope must not be blank")
    commit_type = match.group("type").lower()
    breaking = match.group("bang") is not None or _FOOTER_RE.search(commit.body) is not None
    if breaking:
        bump = BumpKind.MAJOR
    else:
        bump = _TYPE_LEVELS.get(commit_type, BumpKind.NONE)
    return ConventionalCommit(
        type=commit_type,
        scope=scope,
        description=match.group("desc").rstrip(),
        breaking=breaking,
        bump=bump,
    )


def parse_conventional_title(title: str) -> ConventionalCommit:
    """Parse a conventional commit title that has no body."""
    if type(title) is not str:
        raise TypeError(f"title must be str, not {type(title).__name__}")
    return parse_commit(Commit(title))


def _bump_core(version: SemVer, kind: BumpKind) -> tuple[int, int, int]:
    major, minor, patch = version.core
    if kind is BumpKind.MAJOR:
        return (major + 1, 0, 0)
    if kind is BumpKind.MINOR:
        return (major, minor + 1, 0)
    if kind is BumpKind.PATCH:
        return (major, minor, patch + 1)
    return (major, minor, patch)


def _pending_covers(version: SemVer, kind: BumpKind) -> bool:
    """True when a prerelease core already is the release for ``kind``."""
    _, minor, patch = version.core
    if kind is BumpKind.NONE or kind is BumpKind.PATCH:
        return True
    if kind is BumpKind.MINOR:
        return patch == 0
    return minor == 0 and patch == 0


def _prerelease_number(version: SemVer, tag: str) -> int | None:
    if len(version.prerelease) == 2 and version.prerelease[0] == tag:
        number = version.prerelease[1]
        if number.isdigit() and (number == "0" or not number.startswith("0")):
            return int(number)
    return None


def compute_next_version(
    current: str | SemVer,
    commits: Sequence[Commit],
    *,
    prerelease: str | None = None,
) -> BumpResult:
    """Return the next version for ``current`` given ``commits``.

    ``commits`` must be a list or tuple of :class:`Commit` objects (an empty
    sequence is allowed and yields no bump). ``prerelease`` is an optional
    identifier such as ``"rc"``; ``None`` means a release.
    """
    if type(current) not in (str, SemVer):
        raise TypeError(f"current must be str or SemVer, not {type(current).__name__}")
    previous = current if type(current) is SemVer else parse_version(current)
    if type(commits) not in (list, tuple):
        raise TypeError(f"commits must be a list or tuple, not {type(commits).__name__}")
    if prerelease is not None:
        if type(prerelease) is not str:
            raise TypeError(f"prerelease must be str, not {type(prerelease).__name__}")
        if not _PRE_TAG_RE.fullmatch(prerelease):
            raise SemverBumpError(f"invalid prerelease tag: {prerelease!r}")

    parsed = []
    for commit in commits:
        if type(commit) is not Commit:
            raise TypeError(f"commits must hold Commit objects, not {type(commit).__name__}")
        parsed.append(parse_commit(commit))

    kind = max((item.bump for item in parsed), default=BumpKind.NONE)
    releasing = tuple(
        sorted(
            (item for item in parsed if item.bump is not BumpKind.NONE),
            key=lambda item: (-item.bump, item.type, item.scope or "", item.description),
        )
    )

    if kind is BumpKind.NONE and not previous.prerelease:
        return BumpResult(previous, previous, kind, releasing)

    if previous.prerelease and _pending_covers(previous, kind):
        core = previous.core
    else:
        core = _bump_core(previous, kind)
    base = SemVer(*core)

    if prerelease is None:
        version = base
    else:
        same_line = previous.prerelease and previous.core == core
        number = _prerelease_number(previous, prerelease) if same_line else None
        version = SemVer(*core, prerelease=(prerelease, str((number or 0) + 1)))
    return BumpResult(previous, version, kind, releasing)
