"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Rules implemented here:

- ``feat`` commits bump the minor version, ``fix`` and ``perf`` commits bump
  the patch version; other conventional types (``docs``, ``chore``, ...)
  release nothing on their own.
- A breaking change (a ``!`` after the type/scope, or a ``BREAKING CHANGE:`` /
  ``BREAKING-CHANGE:`` line in the commit body) bumps the major version and
  overrides every other rule.
- When the current version is a pre-release whose core already satisfies the
  requested bump (``1.2.0-rc.1`` with a ``fix``), the pre-release is finalized
  without bumping the core again (``1.2.0``).
- With ``prerelease=<label>`` the result is ``<core>-<label>.<n>``; ``n``
  continues from the current pre-release counter when the label and core are
  unchanged, and starts at ``1`` otherwise.

Errors: a wrong argument type raises :class:`TypeError`; a well-typed value
that is malformed raises :class:`SemverBumpError`, a :class:`ValueError`
subclass.  Nothing is silently skipped.

Only the standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Literal, Optional, Union

__all__ = [
    "BumpLevel",
    "CommitMessage",
    "ConventionalCommit",
    "BumpPlan",
    "SemverBumpError",
    "SemVer",
    "parse_semver",
    "parse_commit_title",
    "plan_bump",
    "next_version",
]

BumpLevel = Literal["none", "patch", "minor", "major"]

_LEVEL_ORDER: dict[str, int] = {"none": 0, "patch": 1, "minor": 2, "major": 3}

_TYPE_LEVELS: dict[str, str] = {
    "feat": "minor",
    "fix": "patch",
    "perf": "patch",
}

_NUM = r"(?:0|[1-9][0-9]*)"
_PRE_ID = r"(?:" + _NUM + r"|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_SEMVER_RE = re.compile(
    rf"(?P<major>{_NUM})\.(?P<minor>{_NUM})\.(?P<patch>{_NUM})"
    rf"(?:-(?P<pre>{_PRE_ID}(?:\.{_PRE_ID})*))?"
    r"(?:\+(?P<build>[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?"
)
_PRE_RE = re.compile(rf"{_PRE_ID}(?:\.{_PRE_ID})*")
_BUILD_RE = re.compile(r"[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*")
_LABEL_RE = re.compile(r"[A-Za-z][0-9A-Za-z-]*")
_COUNTER_PRE_RE = re.compile(r"(?P<label>[A-Za-z][0-9A-Za-z-]*)\.(?P<n>0|[1-9][0-9]*)")
_TITLE_RE = re.compile(
    r"(?P<type>[A-Za-z]+)(?:\((?P<scope>[^()\r\n]+)\))?(?P<bang>!)?: (?P<desc>[^\r\n]*\S)"
)
_BREAKING_LINE_RE = re.compile(r"^BREAKING[ -]CHANGE: \S", re.MULTILINE)


class SemverBumpError(ValueError):
    """A value is well-typed but malformed (bad version, title, label, ...)."""


@dataclass(frozen=True)
class SemVer:
    """A parsed SemVer 2.0.0 version. Numeric parts are non-negative ints."""

    major: int
    minor: int
    patch: int
    prerelease: Optional[str] = None
    build: Optional[str] = None

    def __post_init__(self) -> None:
        for name in ("major", "minor", "patch"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise SemverBumpError(f"{name} must be a non-negative int, got {value!r}")
        for name in ("prerelease", "build"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, str):
                raise TypeError(f"{name} must be str or None, got {type(value).__name__}")
        if self.prerelease is not None and _PRE_RE.fullmatch(self.prerelease) is None:
            raise SemverBumpError(f"invalid prerelease: {self.prerelease!r}")
        if self.build is not None and _BUILD_RE.fullmatch(self.build) is None:
            raise SemverBumpError(f"invalid build metadata: {self.build!r}")

    def core(self) -> str:
        return f"{self.major}.{self.minor}.{self.patch}"

    def __str__(self) -> str:
        text = self.core()
        if self.prerelease is not None:
            text += "-" + self.prerelease
        if self.build is not None:
            text += "+" + self.build
        return text


@dataclass(frozen=True)
class CommitMessage:
    """A commit title plus optional body (used to detect breaking-change footers)."""

    title: str
    body: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.title, str):
            raise TypeError(f"title must be str, got {type(self.title).__name__}")
        if not isinstance(self.body, str):
            raise TypeError(f"body must be str, got {type(self.body).__name__}")


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed conventional commit title."""

    type: str
    scope: Optional[str]
    description: str
    breaking: bool
    level: str

    def __post_init__(self) -> None:
        if not isinstance(self.level, str):
            raise TypeError(f"level must be str, got {type(self.level).__name__}")
        if self.level not in _LEVEL_ORDER:
            raise SemverBumpError(f"unknown bump level {self.level!r}")


@dataclass(frozen=True)
class BumpPlan:
    """The outcome of :func:`plan_bump`. Description tuples are sorted."""

    current: SemVer
    level: str
    next_version: Optional[SemVer]
    breaking: tuple[str, ...] = field(default_factory=tuple)
    features: tuple[str, ...] = field(default_factory=tuple)
    fixes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def released(self) -> bool:
        return self.next_version is not None


def parse_semver(text: str) -> SemVer:
    """Parse a strict SemVer 2.0.0 string such as ``1.2.3-rc.1+build.5``."""
    if not isinstance(text, str):
        raise TypeError(f"version must be str, got {type(text).__name__}")
    match = _SEMVER_RE.fullmatch(text)
    if match is None:
        raise SemverBumpError(f"not a SemVer 2.0.0 version: {text!r}")
    return SemVer(
        major=int(match.group("major")),
        minor=int(match.group("minor")),
        patch=int(match.group("patch")),
        prerelease=match.group("pre"),
        build=match.group("build"),
    )


def parse_commit_title(title: str, body: str = "") -> ConventionalCommit:
    """Parse a conventional commit title (and optional body) strictly."""
    if not isinstance(title, str):
        raise TypeError(f"title must be str, got {type(title).__name__}")
    if not isinstance(body, str):
        raise TypeError(f"body must be str, got {type(body).__name__}")
    if title != title.strip() or not title:
        raise SemverBumpError(f"title must be non-empty without surrounding whitespace: {title!r}")
    match = _TITLE_RE.fullmatch(title)
    if match is None:
        raise SemverBumpError(f"not a conventional commit title: {title!r}")
    commit_type = match.group("type").lower()
    scope = match.group("scope")
    breaking = match.group("bang") is not None or _BREAKING_LINE_RE.search(body) is not None
    if breaking:
        level = "major"
    else:
        level = _TYPE_LEVELS.get(commit_type, "none")
    return ConventionalCommit(
        type=commit_type,
        scope=scope,
        description=match.group("desc"),
        breaking=breaking,
        level=level,
    )


def _coerce_commits(commits: Iterable[Union[str, CommitMessage]]) -> list[ConventionalCommit]:
    if isinstance(commits, (str, bytes, Mapping)) or not isinstance(commits, Iterable):
        raise TypeError("commits must be an iterable of str or CommitMessage")
    parsed: list[ConventionalCommit] = []
    for item in commits:
        if isinstance(item, CommitMessage):
            parsed.append(parse_commit_title(item.title, item.body))
        elif isinstance(item, str):
            parsed.append(parse_commit_title(item))
        else:
            raise TypeError(f"commit must be str or CommitMessage, got {type(item).__name__}")
    return parsed


def _bump_core(core: SemVer, level: str, *, pending: bool) -> tuple[int, int, int]:
    """Apply ``level`` to ``core``; ``pending`` means core is an unreleased pre-release."""
    major, minor, patch = core.major, core.minor, core.patch
    if level == "major":
        if pending and minor == 0 and patch == 0:
            return major, minor, patch
        return major + 1, 0, 0
    if level == "minor":
        if pending and patch == 0:
            return major, minor, patch
        return major, minor + 1, 0
    if level == "patch":
        if pending:
            return major, minor, patch
        return major, minor, patch + 1
    raise SemverBumpError(f"cannot bump with level {level!r}")


def _validate_label(prerelease: str) -> str:
    if not isinstance(prerelease, str):
        raise TypeError(f"prerelease must be str or None, got {type(prerelease).__name__}")
    if _LABEL_RE.fullmatch(prerelease) is None:
        raise SemverBumpError(f"prerelease label must match [A-Za-z][0-9A-Za-z-]*: {prerelease!r}")
    return prerelease


def plan_bump(
    current: str,
    commits: Iterable[Union[str, CommitMessage]],
    *,
    prerelease: Optional[str] = None,
) -> BumpPlan:
    """Work out the release for ``commits`` applied on top of ``current``.

    ``next_version`` is ``None`` when no commit warrants a release.
    """
    base = parse_semver(current)
    label = None if prerelease is None else _validate_label(prerelease)
    parsed = _coerce_commits(commits)

    level = "none"
    for commit in parsed:
        if _LEVEL_ORDER[commit.level] > _LEVEL_ORDER[level]:
            level = commit.level

    breaking = tuple(sorted(c.description for c in parsed if c.breaking))
    features = tuple(sorted(c.description for c in parsed if c.level == "minor" and not c.breaking))
    fixes = tuple(sorted(c.description for c in parsed if c.level == "patch" and not c.breaking))

    if level == "none":
        return BumpPlan(base, "none", None, breaking, features, fixes)

    pending = base.prerelease is not None
    major, minor, patch = _bump_core(base, level, pending=pending)
    core = f"{major}.{minor}.{patch}"

    if label is None:
        result = SemVer(major, minor, patch)
    else:
        number = 1
        if pending and base.core() == core:
            counter = _COUNTER_PRE_RE.fullmatch(base.prerelease or "")
            if counter is not None and counter.group("label") == label:
                number = int(counter.group("n")) + 1
        result = SemVer(major, minor, patch, prerelease=f"{label}.{number}")

    return BumpPlan(base, level, result, breaking, features, fixes)


def next_version(
    current: str,
    commits: Iterable[Union[str, CommitMessage]],
    *,
    prerelease: Optional[str] = None,
) -> Optional[str]:
    """Return the next version string, or ``None`` when nothing is releasable."""
    plan = plan_bump(current, commits, prerelease=prerelease)
    return None if plan.next_version is None else str(plan.next_version)
