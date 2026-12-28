"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Pure standard library. The public API is:

- ``parse_semver(text)`` -> ``SemVer`` for a strict SemVer 2.0.0 string.
- ``parse_commit_title(title, body=None)`` -> ``CommitBump`` for a
  conventional commit title ``type(scope)!: description``.
- ``compute_bump(current, titles, *, prerelease=None, strict=True)`` ->
  ``BumpResult``.

Bump rules:

- ``feat`` raises the minor version, ``fix`` and ``perf`` raise the patch
  version. Other types are not releasable.
- A ``!`` after the type/scope, or a ``BREAKING CHANGE:`` /
  ``BREAKING-CHANGE:`` footer in the body, is a breaking change and raises
  the major version regardless of type.
- The highest level among all titles wins.
- A prerelease ``current`` graduates to its core version when the bump
  already covers it (npm ``semver.inc`` behaviour): ``1.2.0-rc.1`` + fix
  gives ``1.2.0``.
- ``prerelease=<identifier>`` produces ``<next core>-<identifier>.<n>``,
  where ``n`` continues from ``current`` when it is the same identifier for
  the same core, and starts at 1 otherwise.
- Build metadata on ``current`` is ignored in the result.

Ordering is deterministic: ``considered``, ``ignored`` and ``malformed``
keep the input order.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional

__all__ = [
    "BumpResult",
    "CommitBump",
    "CommitTitleError",
    "SemVer",
    "SemVerError",
    "compute_bump",
    "parse_commit_title",
    "parse_semver",
]

LEVEL_PATCH = "patch"
LEVEL_MINOR = "minor"
LEVEL_MAJOR = "major"
_LEVEL_RANK = {LEVEL_PATCH: 1, LEVEL_MINOR: 2, LEVEL_MAJOR: 3}

_TYPE_LEVELS = {"feat": LEVEL_MINOR, "fix": LEVEL_PATCH, "perf": LEVEL_PATCH}

_NUMERIC = r"(?:0|[1-9][0-9]*)"
_PRE_ID = r"(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_SEMVER_RE = re.compile(
    rf"({_NUMERIC})\.({_NUMERIC})\.({_NUMERIC})"
    rf"(?:-({_PRE_ID}(?:\.{_PRE_ID})*))?"
    r"(?:\+([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?"
)
_PRE_IDENT_RE = re.compile(rf"{_PRE_ID}")
_TITLE_RE = re.compile(
    r"([a-z]+)"
    r"(?:\(([^()\s][^()\r\n]*)\))?"
    r"(!)?"
    r": (\S.*)"
)
_BREAKING_RE = re.compile(r"^BREAKING[ -]CHANGE: \S", re.MULTILINE)


class SemVerError(ValueError):
    """Raised for a malformed SemVer string or prerelease identifier."""


class CommitTitleError(ValueError):
    """Raised for a commit title that is not a conventional commit."""


@dataclass(frozen=True)
class SemVer:
    """A parsed SemVer 2.0.0 version."""

    major: int
    minor: int
    patch: int
    prerelease: Optional[str] = None
    build: Optional[str] = None

    @property
    def core(self) -> tuple[int, int, int]:
        return (self.major, self.minor, self.patch)

    def core_str(self) -> str:
        return f"{self.major}.{self.minor}.{self.patch}"

    def __str__(self) -> str:
        text = self.core_str()
        if self.prerelease is not None:
            text += "-" + self.prerelease
        if self.build is not None:
            text += "+" + self.build
        return text


@dataclass(frozen=True)
class CommitBump:
    """A parsed conventional commit title and the bump it requests."""

    title: str
    type: str
    scope: Optional[str]
    description: str
    breaking: bool
    level: Optional[str]


@dataclass(frozen=True)
class BumpResult:
    """Outcome of ``compute_bump``.

    ``level`` is ``None`` and ``next_version`` is ``None`` when no title is
    releasable.
    """

    current: str
    level: Optional[str]
    next_version: Optional[str]
    considered: tuple[CommitBump, ...]
    ignored: tuple[str, ...]
    malformed: tuple[str, ...]


def _check_str(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be str, not {type(value).__name__}")
    return value


def parse_semver(text: object) -> SemVer:
    """Parse a strict SemVer 2.0.0 version string."""
    _check_str(text, "text")
    match = _SEMVER_RE.fullmatch(text)
    if match is None:
        raise SemVerError(f"not a SemVer 2.0.0 version: {text!r}")
    major, minor, patch, pre, build = match.groups()
    return SemVer(int(major), int(minor), int(patch), pre, build)


def parse_commit_title(title: object, body: object = None) -> CommitBump:
    """Parse a conventional commit title.

    ``body`` is optional; when given it is scanned for ``BREAKING CHANGE:``
    footers. Raises ``CommitTitleError`` for anything that is not a
    conventional commit title on a single line.
    """
    _check_str(title, "title")
    if body is not None:
        _check_str(body, "body")
    if "\n" in title or "\r" in title or "\x00" in title:
        raise CommitTitleError(f"title must be a single line: {title!r}")
    if title != title.strip():
        raise CommitTitleError(f"title has surrounding whitespace: {title!r}")
    match = _TITLE_RE.fullmatch(title)
    if match is None:
        raise CommitTitleError(f"not a conventional commit title: {title!r}")
    commit_type, scope, bang, description = match.groups()
    if scope is not None and scope.strip() != scope:
        raise CommitTitleError(f"scope has surrounding whitespace: {title!r}")
    breaking = bang is not None or (body is not None and _BREAKING_RE.search(body) is not None)
    if breaking:
        level: Optional[str] = LEVEL_MAJOR
    else:
        level = _TYPE_LEVELS.get(commit_type)
    return CommitBump(
        title=title,
        type=commit_type,
        scope=scope,
        description=description,
        breaking=breaking,
        level=level,
    )


def _graduate_or_bump(current: SemVer, level: str) -> tuple[int, int, int]:
    """Return the next core for ``level``, graduating a prerelease if covered."""
    major, minor, patch = current.core
    if current.prerelease is not None:
        if level == LEVEL_PATCH:
            return major, minor, patch
        if level == LEVEL_MINOR and patch == 0:
            return major, minor, patch
        if level == LEVEL_MAJOR and minor == 0 and patch == 0:
            return major, minor, patch
    if level == LEVEL_MAJOR:
        return major + 1, 0, 0
    if level == LEVEL_MINOR:
        return major, minor + 1, 0
    return major, minor, patch + 1


def _next_prerelease_counter(current: SemVer, identifier: str, core: tuple[int, int, int]) -> int:
    if current.prerelease is None or current.core != core:
        return 1
    prefix = identifier + "."
    if not current.prerelease.startswith(prefix):
        return 1
    tail = current.prerelease[len(prefix):]
    if tail.isdigit() and (tail == "0" or not tail.startswith("0")):
        return int(tail) + 1
    return 1


def compute_bump(
    current: object,
    titles: Iterable[str],
    *,
    prerelease: Optional[str] = None,
    strict: bool = True,
) -> BumpResult:
    """Compute the next version from ``current`` and conventional commit titles.

    ``titles`` must be an iterable of ``str``; a non-string item raises
    ``TypeError``. A malformed title raises ``CommitTitleError`` when
    ``strict`` is true; otherwise it is recorded in ``malformed``.
    ``prerelease`` is an optional identifier such as ``"rc"``.
    """
    current_text = _check_str(current, "current")
    current_version = parse_semver(current_text)
    if prerelease is not None:
        _check_str(prerelease, "prerelease")
        if _PRE_IDENT_RE.fullmatch(prerelease) is None or prerelease.isdigit():
            raise SemVerError(f"invalid prerelease identifier: {prerelease!r}")
    if not isinstance(strict, bool):
        raise TypeError(f"strict must be bool, not {type(strict).__name__}")
    if isinstance(titles, (str, bytes)):
        raise TypeError("titles must be an iterable of str, not a single string")
    try:
        items = list(titles)
    except TypeError as exc:
        raise TypeError("titles must be an iterable of str") from exc

    considered: list[CommitBump] = []
    ignored: list[str] = []
    malformed: list[str] = []
    for item in items:
        _check_str(item, "title")
        try:
            bump = parse_commit_title(item)
        except CommitTitleError:
            if strict:
                raise
            malformed.append(item)
            continue
        if bump.level is None:
            ignored.append(item)
        else:
            considered.append(bump)

    level: Optional[str] = None
    for bump in considered:
        if level is None or _LEVEL_RANK[bump.level] > _LEVEL_RANK[level]:
            level = bump.level

    next_version: Optional[str] = None
    if level is not None:
        core = _graduate_or_bump(current_version, level)
        core_text = "{}.{}.{}".format(*core)
        if prerelease is not None:
            counter = _next_prerelease_counter(current_version, prerelease, core)
            next_version = f"{core_text}-{prerelease}.{counter}"
        else:
            next_version = core_text

    return BumpResult(
        current=current_text,
        level=level,
        next_version=next_version,
        considered=tuple(considered),
        ignored=tuple(ignored),
        malformed=tuple(malformed),
    )
