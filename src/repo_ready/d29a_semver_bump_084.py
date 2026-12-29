"""SemVer 2.0.0 next-version computation from conventional commit titles.

Variant ``d29a-084`` of the ``semver_bump`` utility.  The module is pure
standard library and deterministic: the same inputs always produce the same
output, independent of commit order.

Mapping from conventional commits to bump levels:

- ``type!:`` or a ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footer -> major
- ``feat`` -> minor
- ``fix`` and ``perf`` -> patch
- any other well-formed type (``docs``, ``chore``, ...) -> no release

Pre-release handling:

- A pre-release label (``prerelease="rc"``) produces ``X.Y.Z-rc.1``; repeating
  the same label on the same base increments the counter (``-rc.2``).
- A pre-release current version whose base already satisfies the bump level
  is released by dropping the pre-release part (``1.0.0-rc.3`` + ``fix``
  -> ``1.0.0``); otherwise the base is bumped as usual.

Errors:

- :class:`SemVerError` (a :class:`ValueError`) for malformed version strings
  and invalid pre-release labels.
- :class:`CommitParseError` (a :class:`ValueError`) for malformed commit
  titles.
- :class:`TypeError` for arguments of the wrong type; ``bool`` is never
  accepted where an ``int`` is expected.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Final, Union

__all__ = [
    "BUMP_LEVELS",
    "CommitParseError",
    "ConventionalCommit",
    "SemVer",
    "SemVerError",
    "compare_versions",
    "determine_bump",
    "next_version",
    "parse_commit",
    "parse_version",
    "releasable_commits",
]

MAJOR: Final = "major"
MINOR: Final = "minor"
PATCH: Final = "patch"
BUMP_LEVELS: Final[tuple[str, ...]] = (MAJOR, MINOR, PATCH)
_LEVEL_RANK: Final[dict[str, int]] = {MAJOR: 3, MINOR: 2, PATCH: 1}
_TYPE_LEVEL: Final[dict[str, str]] = {"feat": MINOR, "fix": PATCH, "perf": PATCH}

_NUMERIC_ID = r"0|[1-9][0-9]*"
_ALNUM_ID = r"[0-9]*[A-Za-z-][0-9A-Za-z-]*"
_PRE_ID = rf"(?:{_NUMERIC_ID}|{_ALNUM_ID})"
_BUILD_ID = r"[0-9A-Za-z-]+"
_SEMVER_RE: Final = re.compile(
    rf"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)"
    rf"(?:-({_PRE_ID}(?:\.{_PRE_ID})*))?"
    rf"(?:\+({_BUILD_ID}(?:\.{_BUILD_ID})*))?"
)
_LABEL_RE: Final = re.compile(rf"(?:{_ALNUM_ID})")
_TYPE_RE: Final = re.compile(r"[A-Za-z]+")
_TITLE_RE: Final = re.compile(r"([A-Za-z]+)(?:\(([^()\r\n]+)\))?(!)?: (\S.*)")
_FOOTER_RE: Final = re.compile(r"^BREAKING[ -]CHANGE: \S", re.MULTILINE)
_MAX_INT_DIGITS: Final = 4300  # CPython's int-string conversion limit (3.11+)


class SemVerError(ValueError):
    """Raised for malformed version strings or pre-release labels."""


class CommitParseError(ValueError):
    """Raised for commit titles that are not conventional commits."""


def _check_str(name: str, value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be str, not {type(value).__name__}")
    return value


def _check_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be int, not {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")
    return value


def _numeric_part(text: str, name: str) -> int:
    if len(text) > _MAX_INT_DIGITS:
        raise SemVerError(f"{name} is too large: {len(text)} digits")
    return int(text)


@dataclass(frozen=True)
class SemVer:
    """A SemVer 2.0.0 version.  Construction validates every field."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = field(default=())
    build: tuple[str, ...] = field(default=())

    def __post_init__(self) -> None:
        _check_int("major", self.major)
        _check_int("minor", self.minor)
        _check_int("patch", self.patch)
        for name, value in (("prerelease", self.prerelease), ("build", self.build)):
            if not isinstance(value, tuple):
                raise TypeError(f"{name} must be tuple, not {type(value).__name__}")
            for ident in value:
                _check_str(f"{name} identifier", ident)
        for ident in self.prerelease:
            if not re.fullmatch(_PRE_ID, ident):
                raise SemVerError(f"invalid pre-release identifier: {ident!r}")
        for ident in self.build:
            if not re.fullmatch(_BUILD_ID, ident):
                raise SemVerError(f"invalid build identifier: {ident!r}")

    @property
    def base(self) -> tuple[int, int, int]:
        """The ``(major, minor, patch)`` core."""
        return (self.major, self.minor, self.patch)

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text


def parse_version(text: object) -> SemVer:
    """Parse a strict SemVer 2.0.0 string such as ``"1.2.3-rc.1+build.5"``."""
    _check_str("version", text)
    match = _SEMVER_RE.fullmatch(text)
    if match is None:
        raise SemVerError(f"not a SemVer 2.0.0 version: {text!r}")
    major, minor, patch = (_numeric_part(part, "version core") for part in match.group(1, 2, 3))
    pre = tuple(match.group(4).split(".")) if match.group(4) else ()
    build = tuple(match.group(5).split(".")) if match.group(5) else ()
    return SemVer(major, minor, patch, pre, build)


def _precedence_key(version: SemVer) -> tuple[int, int, int, int, tuple[tuple[int, int, str], ...]]:
    idents: list[tuple[int, int, str]] = []
    for ident in version.prerelease:
        if ident.isdigit():
            idents.append((0, _numeric_part(ident, "pre-release identifier"), ""))
        else:
            idents.append((1, 0, ident))
    # A release (no pre-release part) has higher precedence than any pre-release.
    release_flag = 0 if version.prerelease else 1
    return (version.major, version.minor, version.patch, release_flag, tuple(idents))


def compare_versions(left: object, right: object) -> int:
    """Return -1, 0 or 1 by SemVer precedence.  Build metadata is ignored."""
    a = _as_version(left, "left")
    b = _as_version(right, "right")
    key_a, key_b = _precedence_key(a), _precedence_key(b)
    return (key_a > key_b) - (key_a < key_b)


def _as_version(value: object, name: str) -> SemVer:
    if isinstance(value, SemVer):
        return value
    return parse_version(_check_str(name, value))


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed conventional commit.  ``level`` is derived, never supplied."""

    type: str
    description: str
    scope: str | None = None
    breaking: bool = False

    def __post_init__(self) -> None:
        _check_str("type", self.type)
        if not _TYPE_RE.fullmatch(self.type):
            raise CommitParseError(f"invalid commit type: {self.type!r}")
        _check_str("description", self.description)
        if not self.description or self.description != self.description.strip():
            raise CommitParseError("description must be non-empty without surrounding whitespace")
        if self.scope is not None:
            _check_str("scope", self.scope)
            if not self.scope or re.search(r"[()\r\n]", self.scope):
                raise CommitParseError(f"invalid scope: {self.scope!r}")
        if not isinstance(self.breaking, bool):
            raise TypeError(f"breaking must be bool, not {type(self.breaking).__name__}")

    @property
    def level(self) -> str | None:
        """The bump level this commit requires, or ``None`` for no release."""
        if self.breaking:
            return MAJOR
        return _TYPE_LEVEL.get(self.type.lower())


def parse_commit(title: object, body: object = "") -> ConventionalCommit:
    """Parse a conventional commit title, with an optional message body.

    ``body`` is scanned only for ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:``
    footers.  Raises :class:`CommitParseError` for malformed titles.
    """
    _check_str("title", title)
    _check_str("body", body)
    if "\n" in title or "\r" in title:
        raise CommitParseError("title must be a single line")
    match = _TITLE_RE.fullmatch(title)
    if match is None:
        raise CommitParseError(f"not a conventional commit title: {title!r}")
    type_, scope, bang, description = match.groups()
    breaking = bang is not None or _FOOTER_RE.search(body) is not None
    return ConventionalCommit(
        type=type_.lower(),
        description=description,
        scope=scope,
        breaking=breaking,
    )


CommitLike = Union[str, ConventionalCommit]


def _coerce_commits(commits: object) -> tuple[ConventionalCommit, ...]:
    if isinstance(commits, (str, bytes)) or not isinstance(commits, Sequence):
        raise TypeError(f"commits must be a sequence, not {type(commits).__name__}")
    parsed: list[ConventionalCommit] = []
    for item in commits:
        if isinstance(item, ConventionalCommit):
            parsed.append(item)
        elif isinstance(item, str):
            parsed.append(parse_commit(item))
        else:
            raise TypeError(f"commit must be str or ConventionalCommit, not {type(item).__name__}")
    return tuple(parsed)


def releasable_commits(commits: object) -> tuple[ConventionalCommit, ...]:
    """Return commits that trigger a release, sorted deterministically.

    Sort order: highest level first, then type, scope (absent first) and
    description.  Input order never affects the result.
    """
    parsed = _coerce_commits(commits)
    releasing = [c for c in parsed if c.level is not None]
    return tuple(
        sorted(
            releasing,
            key=lambda c: (-_LEVEL_RANK[c.level], c.type, c.scope or "", c.description),  # type: ignore[index]
        )
    )


def determine_bump(commits: object) -> str | None:
    """Return the highest bump level among ``commits``, or ``None``."""
    levels = [c.level for c in _coerce_commits(commits) if c.level is not None]
    if not levels:
        return None
    return max(levels, key=lambda level: _LEVEL_RANK[level])


def _bump_base(current: SemVer, level: str) -> tuple[int, int, int]:
    major, minor, patch = current.base
    if current.prerelease:
        # The pre-release base already satisfies the level: just release it.
        satisfied = (
            level == PATCH
            or (level == MINOR and patch == 0)
            or (level == MAJOR and minor == 0 and patch == 0)
        )
        if satisfied:
            return (major, minor, patch)
    if level == MAJOR:
        return (major + 1, 0, 0)
    if level == MINOR:
        return (major, minor + 1, 0)
    return (major, minor, patch + 1)


def next_version(
    current: object,
    commits: object,
    *,
    prerelease: object = None,
) -> SemVer:
    """Compute the next SemVer version for ``current`` given ``commits``.

    ``current`` is a SemVer string or :class:`SemVer`.  ``commits`` is a
    sequence of commit titles or :class:`ConventionalCommit` objects.  When no
    commit requires a release, ``current`` is returned unchanged.  When
    ``prerelease`` is given (a non-empty identifier such as ``"rc"``) the
    result carries that pre-release label.  Build metadata is never carried
    over.
    """
    version = _as_version(current, "current")
    level = determine_bump(commits)
    if prerelease is not None:
        _check_str("prerelease", prerelease)
        if not _LABEL_RE.fullmatch(prerelease):
            raise SemVerError(f"invalid pre-release label: {prerelease!r}")
    if level is None:
        return version

    base = _bump_base(version, level)
    if prerelease is None:
        return SemVer(*base)

    same_line = (
        version.prerelease[:1] == (prerelease,)
        and len(version.prerelease) == 2
        and version.prerelease[1].isdigit()
        and version.base == base
    )
    if same_line:
        counter = _numeric_part(version.prerelease[1], "pre-release counter") + 1
    else:
        counter = 1
    return SemVer(*base, (prerelease, str(counter)))
