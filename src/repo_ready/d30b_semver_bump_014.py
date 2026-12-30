"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Pure standard library. The public API is:

- ``parse_version(text)`` -> ``SemVer``: strict ``MAJOR.MINOR.PATCH`` with
  optional ``-prerelease`` and ``+build`` parts (a single leading ``v`` is
  accepted and dropped).
- ``parse_commit_title(title)`` -> ``ParsedTitle``: strict conventional commit
  title ``type[(scope)][!]: description``.
- ``level_for_title(parsed)`` -> ``BumpLevel``.
- ``semver_bump(current, titles, prerelease=None)`` -> ``BumpResult``.

Bump rules, applied to the highest level found in the titles:

- ``!`` after the type/scope (breaking change) -> major.
- ``feat`` -> minor.
- ``fix`` and ``perf`` -> patch.
- any other valid type (``docs``, ``chore``, ...) -> no release.

The bump is taken from the current core version. The result is independent of
the order of ``titles``; ``BumpResult.commits`` is sorted deterministically.

Prerelease handling: with ``prerelease="rc"`` the next version is
``<core>-rc.1``; if ``current`` already is ``<core>-rc.N`` for the same core
and identifier, the counter increments to ``rc.N+1``. Without ``prerelease``,
a release is produced; if ``current`` is a prerelease and no release-worthy
commit exists, the release of its core is produced (graduation).

Invalid input raises ``TypeError`` for wrong types and ``ValueError`` for
malformed values; messages never echo more than the offending index or field.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import IntEnum

__all__ = [
    "BumpLevel",
    "BumpResult",
    "ParsedTitle",
    "SemVer",
    "level_for_title",
    "parse_commit_title",
    "parse_version",
    "semver_bump",
]

_NUMERIC = r"(?:0|[1-9][0-9]*)"
_PRE_IDENT = r"(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_BUILD_IDENT = r"[0-9A-Za-z-]+"
_VERSION_RE = re.compile(
    rf"v?(?P<major>{_NUMERIC})\.(?P<minor>{_NUMERIC})\.(?P<patch>{_NUMERIC})"
    rf"(?:-(?P<pre>{_PRE_IDENT}(?:\.{_PRE_IDENT})*))?"
    rf"(?:\+(?P<build>{_BUILD_IDENT}(?:\.{_BUILD_IDENT})*))?"
)
_IDENT_RE = re.compile(rf"{_PRE_IDENT}")
_BUILD_RE = re.compile(rf"{_BUILD_IDENT}")
_TITLE_RE = re.compile(
    r"(?P<type>[A-Za-z]+)"
    r"(?:\((?P<scope>\S(?:[^()\r\n]*\S)?)\))?"
    r"(?P<bang>!)?"
    r": (?P<desc>\S(?:[^\r\n]*\S)?)"
)
_DIGITS_RE = re.compile(r"[0-9]+")


class BumpLevel(IntEnum):
    """Release size implied by a set of commits; higher means bigger."""

    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


def _check_int(name: str, value: object) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be non-negative")
    return value


def _check_idents(name: str, value: object, pattern: re.Pattern[str]) -> tuple[str, ...]:
    if not isinstance(value, tuple):
        raise TypeError(f"{name} must be a tuple of str")
    for item in value:
        if type(item) is not str:
            raise TypeError(f"{name} items must be str")
        if pattern.fullmatch(item) is None:
            raise ValueError(f"{name} contains an invalid identifier")
    return value


@dataclass(frozen=True)
class SemVer:
    """A SemVer 2.0.0 version. ``prerelease`` and ``build`` are identifier tuples."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _check_int("major", self.major)
        _check_int("minor", self.minor)
        _check_int("patch", self.patch)
        _check_idents("prerelease", self.prerelease, _IDENT_RE)
        _check_idents("build", self.build, _BUILD_RE)

    @property
    def core(self) -> tuple[int, int, int]:
        return (self.major, self.minor, self.patch)

    def precedence_key(self) -> tuple:
        """Sort key implementing SemVer 2.0.0 precedence (build ignored)."""
        if not self.prerelease:
            pre_key: tuple = (1,)
        else:
            parts = []
            for ident in self.prerelease:
                if ident.isdigit():
                    parts.append((0, int(ident), ""))
                else:
                    parts.append((1, 0, ident))
            pre_key = (0, tuple(parts))
        return (self.major, self.minor, self.patch, pre_key)

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text


@dataclass(frozen=True)
class ParsedTitle:
    """A validated conventional commit title."""

    type: str
    scope: str | None
    breaking: bool
    description: str


@dataclass(frozen=True)
class BumpResult:
    """Outcome of ``semver_bump``.

    ``next_version`` is ``None`` when no release is due. ``commits`` holds the
    parsed titles sorted by (level descending, type, scope, description).
    """

    current: SemVer
    level: BumpLevel
    next_version: SemVer | None
    commits: tuple[ParsedTitle, ...] = field(default=())


def parse_version(text: object) -> SemVer:
    """Parse a strict SemVer string. Raises TypeError/ValueError on bad input."""
    if not isinstance(text, str):
        raise TypeError(f"version must be a str, not {type(text).__name__}")
    match = _VERSION_RE.fullmatch(text)
    if match is None:
        raise ValueError("version is not a valid SemVer 2.0.0 string")
    pre = match.group("pre")
    build = match.group("build")
    return SemVer(
        int(match.group("major")),
        int(match.group("minor")),
        int(match.group("patch")),
        tuple(pre.split(".")) if pre else (),
        tuple(build.split(".")) if build else (),
    )


def parse_commit_title(title: object) -> ParsedTitle:
    """Parse ``type[(scope)][!]: description``. Type is lower-cased."""
    if not isinstance(title, str):
        raise TypeError(f"title must be a str, not {type(title).__name__}")
    match = _TITLE_RE.fullmatch(title)
    if match is None:
        raise ValueError("title is not a conventional commit title")
    return ParsedTitle(
        type=match.group("type").lower(),
        scope=match.group("scope"),
        breaking=match.group("bang") is not None,
        description=match.group("desc"),
    )


_LEVEL_BY_TYPE = {"feat": BumpLevel.MINOR, "fix": BumpLevel.PATCH, "perf": BumpLevel.PATCH}


def level_for_title(parsed: ParsedTitle) -> BumpLevel:
    """Return the release level a parsed title implies."""
    if type(parsed) is not ParsedTitle:
        raise TypeError("parsed must be a ParsedTitle")
    if parsed.breaking:
        return BumpLevel.MAJOR
    return _LEVEL_BY_TYPE.get(parsed.type, BumpLevel.NONE)


def _split_prerelease(ids: tuple[str, ...]) -> tuple[tuple[str, ...], int]:
    """Split ``("rc", "3")`` into ``(("rc",), 3)``; no numeric tail gives counter 0."""
    if ids and _DIGITS_RE.fullmatch(ids[-1]):
        return ids[:-1], int(ids[-1])
    return ids, 0


def _bump_core(core: tuple[int, int, int], level: BumpLevel) -> SemVer:
    major, minor, patch = core
    if level is BumpLevel.MAJOR:
        return SemVer(major + 1, 0, 0)
    if level is BumpLevel.MINOR:
        return SemVer(major, minor + 1, 0)
    return SemVer(major, minor, patch + 1)


def _coerce_current(current: object) -> SemVer:
    if isinstance(current, SemVer):
        return current
    if isinstance(current, str):
        return parse_version(current)
    raise TypeError(f"current must be a SemVer or str, not {type(current).__name__}")


def semver_bump(
    current: SemVer | str,
    titles: Sequence[str],
    prerelease: str | None = None,
) -> BumpResult:
    """Compute the next version from ``current`` and conventional commit titles.

    ``titles`` must be a list or tuple of strings (an empty one is allowed).
    ``prerelease`` is ``None`` for a release or a dot-separated identifier
    such as ``"rc"`` or ``"beta.x"`` whose last part is not numeric.
    """
    base = _coerce_current(current)

    if isinstance(titles, (str, bytes, bytearray)) or not isinstance(titles, Sequence):
        raise TypeError("titles must be a list or tuple of str")
    parsed: list[ParsedTitle] = []
    for index, title in enumerate(titles):
        if not isinstance(title, str):
            raise TypeError(f"titles[{index}] must be a str")
        try:
            parsed.append(parse_commit_title(title))
        except ValueError:
            raise ValueError(f"titles[{index}] is not a conventional commit title") from None

    pre_ids: tuple[str, ...] | None = None
    if prerelease is not None:
        if type(prerelease) is not str:
            raise TypeError("prerelease must be a str or None")
        pre_ids = tuple(prerelease.split("."))
        if not all(_IDENT_RE.fullmatch(p) for p in pre_ids) or _DIGITS_RE.fullmatch(pre_ids[-1]):
            raise ValueError("prerelease must be dot-separated identifiers ending in a non-numeric part")

    level = BumpLevel.NONE
    for item in parsed:
        level = max(level, level_for_title(item))
    commits = tuple(
        sorted(
            parsed,
            key=lambda c: (-level_for_title(c), c.type, c.scope or "", c.description, c.breaking),
        )
    )

    core = base.core
    if level is BumpLevel.NONE:
        target_core = core
    else:
        target_core = _bump_core(core, level).core

    if pre_ids is None:
        if level is BumpLevel.NONE:
            next_version = SemVer(*core) if base.prerelease else None
        else:
            next_version = SemVer(*target_core)
        return BumpResult(base, level, next_version, commits)

    same_line = (
        bool(base.prerelease)
        and base.core == target_core
        and _split_prerelease(base.prerelease)[0] == pre_ids
    )
    if same_line:
        counter = _split_prerelease(base.prerelease)[1] + 1
        next_version = SemVer(*target_core, prerelease=pre_ids + (str(counter),))
    elif level is BumpLevel.NONE:
        next_version = None
    else:
        next_version = SemVer(*target_core, prerelease=pre_ids + ("1",))
    return BumpResult(base, level, next_version, commits)
