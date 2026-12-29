"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Public API (stdlib only):

- :class:`SemVer` - frozen, validated version with optional pre-release and
  build metadata.  Build metadata is ignored for equality and precedence.
- :func:`parse_version` - strict ``MAJOR.MINOR.PATCH[-pre][+build]`` parser.
- :func:`compare_versions` - SemVer 2.0.0 precedence comparison (-1, 0, 1).
- :class:`Commit` - a commit title plus optional body.
- :func:`parse_commit` - parse a Conventional Commits title (and body
  footers) into a :class:`ConventionalCommit`.
- :func:`next_version` - compute the next version from a current version and
  a sequence of commits, optionally on a pre-release channel.

Bump rules
----------
- ``feat`` -> minor, ``fix`` / ``perf`` -> patch.
- A breaking change (``type!:`` or a ``BREAKING CHANGE:`` /
  ``BREAKING-CHANGE:`` footer) -> major.  The strongest level wins.
- Other types (``docs``, ``chore``, ...) do not release.  If no commit
  releases, the current version is returned unchanged.
- From a pre-release ``X.Y.Z-pre`` the pending core ``X.Y.Z`` is released
  when the change does not need a higher core than it: a major change on
  ``X.0.0-pre`` gives ``X.0.0``, a minor change on ``X.Y.0-pre`` gives
  ``X.Y.0``, and any patch change gives ``X.Y.Z``.  Otherwise the core is
  bumped as usual.
- With ``prerelease=TAG`` the result is ``core-TAG.0`` when the core changes
  or the tag differs, and ``core-TAG.(n+1)`` when the current pre-release
  already is ``core-TAG.n``.  Without a tag, pre-releases are dropped.

Malformed input raises :class:`SemverBumpError` (a ``ValueError``); values of
the wrong Python type raise :class:`TypeError`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional, Sequence, Tuple, Union

__all__ = [
    "Commit",
    "ConventionalCommit",
    "SemVer",
    "SemverBumpError",
    "compare_versions",
    "next_version",
    "parse_commit",
    "parse_version",
]

_NUMERIC_RE = r"0|[1-9][0-9]*"
_PRE_ID_RE = r"(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_BUILD_ID_RE = r"[0-9A-Za-z-]+"
_IDENT_RE = re.compile(r"[0-9A-Za-z-]+")
_VERSION_RE = re.compile(
    rf"(?P<major>{_NUMERIC_RE})\.(?P<minor>{_NUMERIC_RE})\.(?P<patch>{_NUMERIC_RE})"
    rf"(?:-(?P<pre>{_PRE_ID_RE}(?:\.{_PRE_ID_RE})*))?"
    rf"(?:\+(?P<build>{_BUILD_ID_RE}(?:\.{_BUILD_ID_RE})*))?"
)
_HEADER_RE = re.compile(
    r"(?P<type>[A-Za-z]+)(?:\((?P<scope>[^()\r\n]+)\))?(?P<bang>!)?: (?P<desc>\S.*)"
)
_FOOTER_RE = re.compile(r"BREAKING[ -]CHANGE: (?P<text>\S.*)")
_RELEASE_LEVEL = {"feat": "minor", "fix": "patch", "perf": "patch"}
_LEVEL_RANK = {"patch": 1, "minor": 2, "major": 3}


class SemverBumpError(ValueError):
    """Raised for malformed versions, commit titles, or pre-release tags."""


def _check_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    if value < 0:
        raise SemverBumpError(f"{name} must be >= 0, got {value}")
    return value


def _check_ident_tuple(name: str, value: object, *, prerelease: bool) -> Tuple[str, ...]:
    if not isinstance(value, tuple):
        raise TypeError(f"{name} must be a tuple of str, not {type(value).__name__}")
    for item in value:
        if not isinstance(item, str):
            raise TypeError(f"{name} items must be str, not {type(item).__name__}")
        if not _IDENT_RE.fullmatch(item):
            raise SemverBumpError(f"invalid {name} identifier: {item!r}")
        if prerelease and item.isdigit() and len(item) > 1 and item[0] == "0":
            raise SemverBumpError(f"numeric pre-release identifier has leading zero: {item!r}")
    return value


@dataclass(frozen=True)
class SemVer:
    """A validated SemVer 2.0.0 version.

    ``build`` is kept for round-tripping but ignored for equality and ordering.
    """

    major: int
    minor: int
    patch: int
    prerelease: Tuple[str, ...] = ()
    build: Tuple[str, ...] = field(default=(), compare=False)

    def __post_init__(self) -> None:
        _check_int("major", self.major)
        _check_int("minor", self.minor)
        _check_int("patch", self.patch)
        _check_ident_tuple("prerelease", self.prerelease, prerelease=True)
        _check_ident_tuple("build", self.build, prerelease=False)

    @property
    def core(self) -> Tuple[int, int, int]:
        return (self.major, self.minor, self.patch)

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text


def parse_version(text: object) -> SemVer:
    """Parse ``MAJOR.MINOR.PATCH[-pre][+build]`` strictly (no ``v`` prefix)."""
    if not isinstance(text, str):
        raise TypeError(f"version must be str, not {type(text).__name__}")
    match = _VERSION_RE.fullmatch(text)
    if match is None:
        raise SemverBumpError(f"not a valid SemVer 2.0.0 version: {text!r}")
    pre = match.group("pre")
    build = match.group("build")
    return SemVer(
        int(match.group("major")),
        int(match.group("minor")),
        int(match.group("patch")),
        tuple(pre.split(".")) if pre else (),
        tuple(build.split(".")) if build else (),
    )


def _pre_key(identifiers: Tuple[str, ...]) -> tuple:
    key = []
    for ident in identifiers:
        if ident.isdigit():
            key.append((0, int(ident), ""))
        else:
            key.append((1, 0, ident))
    return tuple(key)


def compare_versions(a: object, b: object) -> int:
    """Return -1, 0 or 1 by SemVer precedence. Accepts SemVer or version str."""
    left = _coerce_version(a)
    right = _coerce_version(b)
    if left.core != right.core:
        return -1 if left.core < right.core else 1
    if left.prerelease == right.prerelease:
        return 0
    if not left.prerelease:
        return 1
    if not right.prerelease:
        return -1
    lk, rk = _pre_key(left.prerelease), _pre_key(right.prerelease)
    if lk == rk:
        return 0
    return -1 if lk < rk else 1


def _coerce_version(value: object) -> SemVer:
    if isinstance(value, SemVer):
        return value
    return parse_version(value)


@dataclass(frozen=True)
class Commit:
    """A commit: its single-line title and the (possibly empty) body."""

    title: str
    body: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.title, str):
            raise TypeError(f"title must be str, not {type(self.title).__name__}")
        if not isinstance(self.body, str):
            raise TypeError(f"body must be str, not {type(self.body).__name__}")
        if not self.title or "\n" in self.title or "\r" in self.title:
            raise SemverBumpError("commit title must be a non-empty single line")


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed Conventional Commits record."""

    type: str
    scope: Optional[str]
    description: str
    breaking: bool

    @property
    def level(self) -> Optional[str]:
        """Release level this commit needs: ``major``, ``minor``, ``patch`` or None."""
        if self.breaking:
            return "major"
        return _RELEASE_LEVEL.get(self.type)


def parse_commit(commit: Union[str, Commit]) -> ConventionalCommit:
    """Parse a commit title (str) or :class:`Commit` into a conventional record."""
    if isinstance(commit, str):
        commit = Commit(commit)
    elif not isinstance(commit, Commit):
        raise TypeError(f"commit must be str or Commit, not {type(commit).__name__}")
    title = commit.title
    if title != title.strip():
        raise SemverBumpError(f"commit title has surrounding whitespace: {title!r}")
    match = _HEADER_RE.fullmatch(title)
    if match is None:
        raise SemverBumpError(f"not a conventional commit title: {title!r}")
    breaking = match.group("bang") is not None
    for line in commit.body.replace("\r\n", "\n").split("\n"):
        if _FOOTER_RE.fullmatch(line.rstrip()):
            breaking = True
            break
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=match.group("scope"),
        description=match.group("desc"),
        breaking=breaking,
    )


def _strongest_level(commits: Sequence[object]) -> Optional[str]:
    best: Optional[str] = None
    for item in commits:
        level = parse_commit(item).level  # type: ignore[arg-type]
        if level is not None and (best is None or _LEVEL_RANK[level] > _LEVEL_RANK[best]):
            best = level
    return best


def _bumped_core(core: Tuple[int, int, int], level: str) -> Tuple[int, int, int]:
    major, minor, patch = core
    if level == "major":
        return (major + 1, 0, 0)
    if level == "minor":
        return (major, minor + 1, 0)
    return (major, minor, patch + 1)


def _pending_core(core: Tuple[int, int, int], level: str) -> Tuple[int, int, int]:
    """Core to release from a pre-release ``core-pre`` for a change of ``level``."""
    _, minor, patch = core
    if level == "major" and minor == 0 and patch == 0:
        return core
    if level == "minor" and patch == 0:
        return core
    if level == "patch":
        return core
    return _bumped_core(core, level)


def _validate_tag(tag: object) -> str:
    if not isinstance(tag, str):
        raise TypeError(f"prerelease must be str, not {type(tag).__name__}")
    if not _IDENT_RE.fullmatch(tag) or tag.isdigit():
        raise SemverBumpError(f"invalid prerelease tag: {tag!r}")
    return tag


def next_version(
    current: object,
    commits: object,
    *,
    prerelease: Optional[str] = None,
) -> SemVer:
    """Return the next version after applying ``commits`` to ``current``.

    ``current`` is a :class:`SemVer` or a version string. ``commits`` must be a
    list or tuple whose items are commit title strings or :class:`Commit`
    objects.  ``prerelease`` (``None`` means no pre-release) is an identifier
    such as ``"rc"``.  Every commit is validated, even ones that do not release.
    """
    cur = _coerce_version(current)
    if not isinstance(commits, (list, tuple)):
        raise TypeError(f"commits must be a list or tuple, not {type(commits).__name__}")
    tag = None if prerelease is None else _validate_tag(prerelease)
    level = _strongest_level(list(commits))
    if level is None:
        return cur

    core = cur.core
    if cur.prerelease:
        target = _pending_core(core, level)
        if target == core:
            if tag is None:
                return SemVer(*core)
            if (
                len(cur.prerelease) == 2
                and cur.prerelease[0] == tag
                and cur.prerelease[1].isdigit()
            ):
                return SemVer(*core, prerelease=(tag, str(int(cur.prerelease[1]) + 1)))
            return SemVer(*core, prerelease=(tag, "0"))
    else:
        target = _bumped_core(core, level)

    if tag is None:
        return SemVer(*target)
    return SemVer(*target, prerelease=(tag, "0"))
