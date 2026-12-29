"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Variant d29a-044. Pure standard library, no external dependencies.

Bump rules (per commit, the release bump is the strongest one found):

- ``!`` after the type/scope, or a ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:``
  footer line in the commit body -> MAJOR.
- ``feat`` -> MINOR.
- ``fix`` and ``perf`` -> PATCH.
- any other well-formed type (``docs``, ``chore``, ...) -> NONE.

Prerelease handling:

- When ``current`` is a prerelease (``X.Y.Z-pre``) it already targets the
  core ``X.Y.Z``. A bump that does not go beyond that target graduates to
  the core: MAJOR on ``X.0.0-pre``, MINOR on ``X.Y.0-pre`` and PATCH on any
  prerelease resolve to ``X.Y.Z``. Larger bumps increment as usual.
- With ``prerelease=<label>`` the result is ``core-<label>.<n>``. ``n``
  continues an existing ``<label>.<n>`` prerelease of the same core, and
  otherwise starts at 1.
- Build metadata of ``current`` is dropped from the result.
- When no commit warrants a release (bump NONE), there is no next version
  and ``next_version`` is ``None``.

Public API: :func:`parse_semver`, :func:`format_semver`,
:func:`parse_conventional_title`, :func:`parse_commit`,
:func:`compute_bump`, :func:`next_version`. Inputs are validated: wrong
Python types raise :class:`TypeError`; well-typed but invalid values raise
:class:`SemverBumpError` (a :class:`ValueError`).
"""

from __future__ import annotations

import enum
import re
from dataclasses import dataclass, field
from typing import Optional, Sequence, Union

__all__ = [
    "BumpKind",
    "BumpResult",
    "CommitRecord",
    "ConventionalCommit",
    "SemVer",
    "SemverBumpError",
    "compute_bump",
    "format_semver",
    "next_version",
    "parse_commit",
    "parse_conventional_title",
    "parse_semver",
]


class SemverBumpError(ValueError):
    """Raised when a value is well-typed but malformed."""


class BumpKind(enum.IntEnum):
    """Release strength; higher values dominate."""

    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


_NUM = r"(?:0|[1-9][0-9]*)"
_PRE_ID = r"(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_SEMVER_RE = re.compile(
    rf"(?P<major>{_NUM})\.(?P<minor>{_NUM})\.(?P<patch>{_NUM})"
    rf"(?:-(?P<pre>{_PRE_ID}(?:\.{_PRE_ID})*))?"
    rf"(?:\+(?P<build>[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?"
)
_LABEL_RE = re.compile(r"[A-Za-z][0-9A-Za-z-]*")
_PRE_ID_RE = re.compile(_PRE_ID)
_BUILD_ID_RE = re.compile(r"[0-9A-Za-z-]+")
_COUNTER_RE = re.compile(_NUM)
_TITLE_RE = re.compile(
    r"(?P<type>[a-z]+)"
    r"(?:\((?P<scope>[^()\r\n\t ][^()\r\n]*)\))?"
    r"(?P<bang>!)?"
    r": (?P<desc>[^\r\n]*[^\r\n\t ])"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: \S", re.MULTILINE)

_TYPE_BUMPS = {"feat": BumpKind.MINOR, "fix": BumpKind.PATCH, "perf": BumpKind.PATCH}


@dataclass(frozen=True)
class SemVer:
    """A parsed SemVer 2.0.0 version."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("major", "minor", "patch"):
            value = getattr(self, name)
            if type(value) is not int:
                raise TypeError(f"{name} must be int, got {type(value).__name__}")
            if value < 0:
                raise SemverBumpError(f"{name} must be non-negative, got {value!r}")
        if type(self.prerelease) is not tuple or not all(type(p) is str for p in self.prerelease):
            raise TypeError("prerelease must be a tuple of str")
        if type(self.build) is not tuple or not all(type(b) is str for b in self.build):
            raise TypeError("build must be a tuple of str")
        for p in self.prerelease:
            if _PRE_ID_RE.fullmatch(p) is None:
                raise SemverBumpError(f"invalid prerelease identifier: {p!r}")
        for b in self.build:
            if _BUILD_ID_RE.fullmatch(b) is None:
                raise SemverBumpError(f"invalid build identifier: {b!r}")

    @property
    def core(self) -> tuple[int, int, int]:
        return (self.major, self.minor, self.patch)


@dataclass(frozen=True)
class CommitRecord:
    """A commit title with its optional body (used for breaking footers)."""

    title: str
    body: str = ""

    def __post_init__(self) -> None:
        if type(self.title) is not str:
            raise TypeError("CommitRecord.title must be str")
        if type(self.body) is not str:
            raise TypeError("CommitRecord.body must be str")


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed conventional commit title."""

    title: str
    type: str
    scope: Optional[str]
    description: str
    breaking: bool
    bump: BumpKind


@dataclass(frozen=True)
class BumpResult:
    """Outcome of :func:`compute_bump`.

    ``commits`` are ordered deterministically: strongest bump first, then
    type, scope, description and title.
    """

    current: SemVer
    bump: BumpKind
    next_version: Optional[SemVer]
    commits: tuple[ConventionalCommit, ...] = field(default=())


def parse_semver(text: object) -> SemVer:
    """Parse a strict SemVer 2.0.0 string (no ``v`` prefix, no whitespace)."""
    if type(text) is not str:
        raise TypeError(f"version must be str, got {type(text).__name__}")
    m = _SEMVER_RE.fullmatch(text)
    if m is None:
        raise SemverBumpError(f"not a SemVer 2.0.0 version: {text!r}")
    pre = tuple(m.group("pre").split(".")) if m.group("pre") else ()
    build = tuple(m.group("build").split(".")) if m.group("build") else ()
    return SemVer(int(m.group("major")), int(m.group("minor")), int(m.group("patch")), pre, build)


def format_semver(version: SemVer) -> str:
    """Render a :class:`SemVer` as ``MAJOR.MINOR.PATCH[-pre][+build]``."""
    if type(version) is not SemVer:
        raise TypeError("version must be a SemVer")
    text = f"{version.major}.{version.minor}.{version.patch}"
    if version.prerelease:
        text += "-" + ".".join(version.prerelease)
    if version.build:
        text += "+" + ".".join(version.build)
    return text


def parse_conventional_title(title: object) -> ConventionalCommit:
    """Parse ``type(scope)!: description``; the body is not considered."""
    if type(title) is not str:
        raise TypeError(f"title must be str, got {type(title).__name__}")
    m = _TITLE_RE.fullmatch(title)
    if m is None:
        raise SemverBumpError(f"not a conventional commit title: {title!r}")
    kind = m.group("type")
    breaking = m.group("bang") is not None
    if breaking:
        bump = BumpKind.MAJOR
    else:
        bump = _TYPE_BUMPS.get(kind, BumpKind.NONE)
    return ConventionalCommit(
        title=title,
        type=kind,
        scope=m.group("scope"),
        description=m.group("desc"),
        breaking=breaking,
        bump=bump,
    )


def parse_commit(record: object) -> ConventionalCommit:
    """Parse a :class:`CommitRecord` or a plain title string.

    A ``BREAKING CHANGE:`` footer in the body makes the commit breaking.
    """
    if isinstance(record, str):
        return parse_conventional_title(record)
    if type(record) is not CommitRecord:
        raise TypeError(f"commit must be str or CommitRecord, got {type(record).__name__}")
    parsed = parse_conventional_title(record.title)
    if parsed.breaking or not _BREAKING_FOOTER_RE.search(record.body):
        return parsed
    return ConventionalCommit(
        title=parsed.title,
        type=parsed.type,
        scope=parsed.scope,
        description=parsed.description,
        breaking=True,
        bump=BumpKind.MAJOR,
    )


def _core_target(current: SemVer, bump: BumpKind) -> tuple[int, int, int]:
    major, minor, patch = current.core
    if current.prerelease:
        # A prerelease already targets its core; a bump that does not go
        # beyond that target graduates to the core.
        if bump is BumpKind.MAJOR:
            return (major, 0, 0) if (minor, patch) == (0, 0) else (major + 1, 0, 0)
        if bump is BumpKind.MINOR:
            return (major, minor, 0) if patch == 0 else (major, minor + 1, 0)
        return (major, minor, patch)
    if bump is BumpKind.MAJOR:
        return (major + 1, 0, 0)
    if bump is BumpKind.MINOR:
        return (major, minor + 1, 0)
    return (major, minor, patch + 1)


def _validate_label(label: object) -> Optional[str]:
    if label is None:
        return None
    if type(label) is not str:
        raise TypeError(f"prerelease must be str or None, got {type(label).__name__}")
    if _LABEL_RE.fullmatch(label) is None:
        raise SemverBumpError(f"invalid prerelease label: {label!r}")
    return label


def _validate_commits(commits: object) -> Sequence[Union[str, CommitRecord]]:
    if type(commits) not in (list, tuple):
        raise TypeError(f"commits must be a list or tuple, got {type(commits).__name__}")
    return commits


def compute_bump(
    current: Union[str, SemVer],
    commits: Sequence[Union[str, CommitRecord]],
    prerelease: Optional[str] = None,
) -> BumpResult:
    """Compute the release bump and next version for ``commits``.

    ``current`` is a SemVer string or :class:`SemVer`. ``commits`` is a list
    or tuple of commit titles (``str``) or :class:`CommitRecord` values.
    ``prerelease`` is an optional label such as ``"rc"``.
    """
    if type(current) is str:
        current_v = parse_semver(current)
    elif type(current) is SemVer:
        current_v = current
    else:
        raise TypeError(f"current must be str or SemVer, got {type(current).__name__}")
    label = _validate_label(prerelease)
    parsed = [parse_commit(c) for c in _validate_commits(commits)]
    ordered = tuple(
        sorted(parsed, key=lambda c: (-int(c.bump), c.type, c.scope or "", c.description, c.title))
    )
    bump = max((c.bump for c in parsed), default=BumpKind.NONE)
    if bump is BumpKind.NONE:
        return BumpResult(current_v, bump, None, ordered)

    core = _core_target(current_v, bump)
    if label is None:
        result = SemVer(*core)
    else:
        n = 1
        pre = current_v.prerelease
        if (
            current_v.core == core
            and len(pre) == 2
            and pre[0] == label
            and _COUNTER_RE.fullmatch(pre[1]) is not None
        ):
            n = int(pre[1]) + 1
        result = SemVer(core[0], core[1], core[2], (label, str(n)))
    return BumpResult(current_v, bump, result, ordered)


def next_version(
    current: Union[str, SemVer],
    commits: Sequence[Union[str, CommitRecord]],
    prerelease: Optional[str] = None,
) -> Optional[SemVer]:
    """Return the next :class:`SemVer`, or ``None`` when no release is due."""
    return compute_bump(current, commits, prerelease).next_version
