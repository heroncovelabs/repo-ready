"""Compute the next SemVer 2.0.0 version from conventional commit messages.

Public API
----------
``parse_version(text)``
    Parse a strict SemVer 2.0.0 string into :class:`SemVer`.
``parse_commit_message(message)``
    Parse one conventional commit message (header line plus optional body)
    into :class:`ConventionalCommit`.
``compute_next_version(current, messages, *, prerelease=None)``
    Return a :class:`BumpResult` describing the release implied by the
    messages.

Bump rules
----------
- A breaking change (``type!:`` header or a ``BREAKING CHANGE:`` /
  ``BREAKING-CHANGE:`` footer line) is a ``major`` bump, whatever the type.
- ``feat`` is a ``minor`` bump.
- ``fix`` and ``perf`` are ``patch`` bumps.
- The other recognised types (``build``, ``chore``, ``ci``, ``docs``,
  ``refactor``, ``revert``, ``style``, ``test``) do not bump.
- The strongest bump among all messages wins.  Without any bumping message
  the current version is returned unchanged.

Prerelease handling follows the usual npm ``inc`` semantics: when the current
version is a prerelease, the pending core version is released instead of being
bumped again (``1.2.3-rc.1`` + patch gives ``1.2.3``; ``1.2.0-rc.1`` + minor
gives ``1.2.0``).  With ``prerelease="rc"`` the result is ``X.Y.Z-rc.1``, or
``rc.N+1`` when the current version already is ``rc.N`` for the same core.

Errors
------
Wrong argument types raise :class:`TypeError`.  Well-typed but malformed
values (bad version strings, unknown commit types, empty messages, ...) raise
:class:`SemverBumpError`, a :class:`ValueError` subclass.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Sequence, Union

__all__ = [
    "SemverBumpError",
    "SemVer",
    "ConventionalCommit",
    "BumpResult",
    "parse_version",
    "parse_commit_message",
    "compute_next_version",
]


class SemverBumpError(ValueError):
    """A value is well typed but malformed (version, commit, prerelease id)."""


_NUMERIC_ID = r"(?:0|[1-9][0-9]*)"
_ALNUM_ID = r"[0-9A-Za-z-]+"
_PRE_ID = r"(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_VERSION_RE = re.compile(
    rf"(?P<major>{_NUMERIC_ID})\.(?P<minor>{_NUMERIC_ID})\.(?P<patch>{_NUMERIC_ID})"
    rf"(?:-(?P<pre>{_PRE_ID}(?:\.{_PRE_ID})*))?"
    rf"(?:\+(?P<build>{_ALNUM_ID}(?:\.{_ALNUM_ID})*))?"
)
_PRERELEASE_ID_RE = re.compile(r"[0-9A-Za-z-]*[A-Za-z-][0-9A-Za-z-]*")
_PRE_IDENT_RE = re.compile(_PRE_ID)
_BUILD_IDENT_RE = re.compile(_ALNUM_ID)

_HEADER_RE = re.compile(
    r"(?P<type>[a-z]+)"
    r"(?:\((?P<scope>[A-Za-z0-9_./-]+)\))?"
    r"(?P<bang>!)?"
    r": (?P<description>[^\s](?:.*[^\s])?)"
)
_BREAKING_FOOTER_RE = re.compile(r"BREAKING[ -]CHANGE: \S")

_LEVEL_RANK = {"none": 0, "patch": 1, "minor": 2, "major": 3}
_TYPE_LEVEL = {
    "build": "none",
    "chore": "none",
    "ci": "none",
    "docs": "none",
    "feat": "minor",
    "fix": "patch",
    "perf": "patch",
    "refactor": "none",
    "revert": "none",
    "style": "none",
    "test": "none",
}


def _check_int(name: str, value: object) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be int, not {type(value).__name__}")
    if value < 0:
        raise SemverBumpError(f"{name} must be non-negative, got {value}")
    return value


def _check_str(name: str, value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be str, not {type(value).__name__}")
    return value


@dataclass(frozen=True)
class SemVer:
    """A SemVer 2.0.0 version. Identifiers are stored as plain strings."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _check_int("major", self.major)
        _check_int("minor", self.minor)
        _check_int("patch", self.patch)
        if not isinstance(self.prerelease, tuple):
            raise TypeError("prerelease must be a tuple of str")
        if not isinstance(self.build, tuple):
            raise TypeError("build must be a tuple of str")
        for ident in self.prerelease:
            _check_str("prerelease identifier", ident)
            if not _PRE_IDENT_RE.fullmatch(ident):
                raise SemverBumpError(f"invalid prerelease identifier {ident!r}")
        for ident in self.build:
            _check_str("build identifier", ident)
            if not _BUILD_IDENT_RE.fullmatch(ident):
                raise SemverBumpError(f"invalid build identifier {ident!r}")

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


@dataclass(frozen=True)
class ConventionalCommit:
    """One parsed conventional commit header."""

    type: str
    scope: str | None
    description: str
    breaking: bool
    level: str


@dataclass(frozen=True)
class BumpResult:
    """Outcome of :func:`compute_next_version`.

    ``level`` is one of ``"none"``, ``"patch"``, ``"minor"`` or ``"major"``.
    ``commits`` are sorted by descending bump strength, then type, scope,
    description, so the result does not depend on input order.
    """

    current: SemVer
    next: SemVer
    level: str
    commits: tuple[ConventionalCommit, ...] = field(default=())


def parse_version(text: str) -> SemVer:
    """Parse a strict SemVer 2.0.0 string such as ``"1.2.3-rc.1+build.5"``."""
    _check_str("version", text)
    match = _VERSION_RE.fullmatch(text)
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


def parse_commit_message(message: str) -> ConventionalCommit:
    """Parse a conventional commit message.

    The first line is the header ``type(scope)!: description``.  Later lines
    are the body; a line starting with ``BREAKING CHANGE: `` or
    ``BREAKING-CHANGE: `` marks the commit as breaking.
    """
    _check_str("message", message)
    if "\r" in message:
        raise SemverBumpError("message must use \\n line endings only")
    header, *body = message.split("\n")
    match = _HEADER_RE.fullmatch(header)
    if match is None:
        raise SemverBumpError(f"not a conventional commit header: {header!r}")
    commit_type = match.group("type")
    if commit_type not in _TYPE_LEVEL:
        raise SemverBumpError(f"unknown commit type {commit_type!r}")
    breaking = match.group("bang") is not None or any(
        _BREAKING_FOOTER_RE.match(line) for line in body
    )
    level = "major" if breaking else _TYPE_LEVEL[commit_type]
    return ConventionalCommit(
        type=commit_type,
        scope=match.group("scope"),
        description=match.group("description"),
        breaking=breaking,
        level=level,
    )


def _pending_core(current: SemVer, level: str) -> tuple[int, int, int]:
    """Core version after applying ``level``, releasing a pending prerelease."""
    major, minor, patch = current.core
    pending = bool(current.prerelease)
    if level == "major":
        if pending and minor == 0 and patch == 0:
            return (major, 0, 0)
        return (major + 1, 0, 0)
    if level == "minor":
        if pending and patch == 0:
            return (major, minor, 0)
        return (major, minor + 1, 0)
    # patch
    if pending:
        return (major, minor, patch)
    return (major, minor, patch + 1)


def _next_prerelease(
    current: SemVer, core: tuple[int, int, int], prerelease: str
) -> tuple[str, ...]:
    if current.prerelease and current.core == core:
        ids = current.prerelease
        if len(ids) == 2 and ids[0] == prerelease and ids[1].isdigit():
            return (prerelease, str(int(ids[1]) + 1))
    return (prerelease, "1")


def compute_next_version(
    current: Union[str, SemVer],
    messages: Sequence[str],
    *,
    prerelease: str | None = None,
) -> BumpResult:
    """Compute the next version implied by conventional commit ``messages``.

    ``current`` is a SemVer string or :class:`SemVer`.  ``messages`` must be a
    list or tuple of commit messages (an empty one is allowed and yields no
    bump).  ``prerelease`` is an optional identifier such as ``"rc"``; when
    given, the result is a prerelease of the next core version.
    """
    if isinstance(current, str):
        current_version = parse_version(current)
    elif isinstance(current, SemVer):
        current_version = current
    else:
        raise TypeError(
            f"current must be str or SemVer, not {type(current).__name__}"
        )
    if not isinstance(messages, (list, tuple)):
        raise TypeError(
            f"messages must be a list or tuple, not {type(messages).__name__}"
        )
    if prerelease is not None:
        _check_str("prerelease", prerelease)
        if not _PRERELEASE_ID_RE.fullmatch(prerelease):
            raise SemverBumpError(f"invalid prerelease identifier {prerelease!r}")

    commits = [parse_commit_message(message) for message in messages]
    level = max((c.level for c in commits), key=_LEVEL_RANK.__getitem__, default="none")
    ordered = tuple(
        sorted(
            commits,
            key=lambda c: (
                -_LEVEL_RANK[c.level],
                c.type,
                c.scope or "",
                c.description,
                c.breaking,
            ),
        )
    )

    if level == "none":
        return BumpResult(current_version, current_version, "none", ordered)

    core = _pending_core(current_version, level)
    pre = _next_prerelease(current_version, core, prerelease) if prerelease else ()
    next_version = SemVer(core[0], core[1], core[2], pre, ())
    return BumpResult(current_version, next_version, level, ordered)
