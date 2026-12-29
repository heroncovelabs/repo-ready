"""Compute the next SemVer 2.0.0 version from conventional commit titles.

Public API:

- :class:`Version` -- an immutable, validated SemVer 2.0.0 version with
  spec-compliant precedence (build metadata is ignored for ordering).
- :func:`parse_version` -- parse ``MAJOR.MINOR.PATCH[-pre][+build]`` text.
- :func:`parse_commit_title` -- parse one Conventional Commits title into a
  :class:`ParsedCommit`.
- :func:`bump_level` -- the highest :class:`BumpLevel` implied by titles.
- :func:`next_version` -- the version after applying the titles, with
  optional prerelease label handling.
- :func:`sort_versions` -- deterministic ascending precedence ordering.

Bump rules: a ``!`` after the type/scope marks a breaking change (MAJOR);
``feat`` gives MINOR; ``fix`` and ``perf`` give PATCH; every other type
(``docs``, ``chore``, ...) gives no bump.

Pre-release rules follow ``node-semver``: bumping a pre-release drops the
pre-release when the release it targets is already the pending one (for
example ``1.2.0-rc.1`` + a fix gives ``1.2.0``), otherwise the core is
bumped normally.

Invalid input raises :class:`SemverBumpError` (a ``ValueError``); values of
the wrong Python type raise :class:`TypeError`. The module depends only on
the standard library.
"""

from __future__ import annotations

import enum
import re
from dataclasses import dataclass
from typing import Final, Sequence, Union

__all__ = [
    "BumpLevel",
    "ParsedCommit",
    "SemverBumpError",
    "Version",
    "bump_level",
    "next_version",
    "parse_commit_title",
    "parse_version",
    "sort_versions",
]


class SemverBumpError(ValueError):
    """Raised when a version string, commit title or label is malformed."""


_NUMERIC_ID = r"0|[1-9][0-9]*"
_PRE_ID = r"(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_BUILD_ID = r"[0-9A-Za-z-]+"
_VERSION_RE: Final = re.compile(
    rf"(?P<major>{_NUMERIC_ID})\.(?P<minor>{_NUMERIC_ID})\.(?P<patch>{_NUMERIC_ID})"
    rf"(?:-(?P<pre>{_PRE_ID}(?:\.{_PRE_ID})*))?"
    rf"(?:\+(?P<build>{_BUILD_ID}(?:\.{_BUILD_ID})*))?"
)
_LABEL_RE: Final = re.compile(r"[0-9A-Za-z-]+")
_TITLE_RE: Final = re.compile(
    r"(?P<type>[A-Za-z]+)(?:\((?P<scope>[^()\r\n]+)\))?(?P<bang>!)?: (?P<desc>[^\r\n]*)"
)


def _check_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    if value < 0:
        raise SemverBumpError(f"{name} must be >= 0, got {value}")
    return value


def _check_identifiers(name: str, values: object, *, numeric_rule: bool) -> tuple[str, ...]:
    if not isinstance(values, tuple):
        raise TypeError(f"{name} must be a tuple of str, not {type(values).__name__}")
    for item in values:
        if not isinstance(item, str):
            raise TypeError(f"{name} items must be str, not {type(item).__name__}")
        if not item or not _LABEL_RE.fullmatch(item):
            raise SemverBumpError(f"invalid {name} identifier: {item!r}")
        if numeric_rule and item.isdigit() and len(item) > 1 and item[0] == "0":
            raise SemverBumpError(f"numeric {name} identifier has leading zero: {item!r}")
    return values


@dataclass(frozen=True, eq=False)
class Version:
    """An immutable SemVer 2.0.0 version.

    ``prerelease`` and ``build`` are tuples of dot-separated identifiers.
    Equality and ordering use SemVer precedence, so build metadata does not
    affect comparisons (``1.0.0+a == 1.0.0+b``).
    """

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _check_int("major", self.major)
        _check_int("minor", self.minor)
        _check_int("patch", self.patch)
        _check_identifiers("prerelease", self.prerelease, numeric_rule=True)
        _check_identifiers("build", self.build, numeric_rule=False)

    def _key(self) -> tuple[int, int, int, int, tuple[tuple[int, object], ...]]:
        if not self.prerelease:
            return (self.major, self.minor, self.patch, 1, ())
        idents = tuple(
            (0, int(p)) if p.isdigit() else (1, p) for p in self.prerelease
        )
        return (self.major, self.minor, self.patch, 0, idents)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key() == other._key()

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key() < other._key()

    def __le__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key() <= other._key()

    def __gt__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key() > other._key()

    def __ge__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._key() >= other._key()

    def __hash__(self) -> int:
        return hash(self._key())

    def __str__(self) -> str:
        text = f"{self.major}.{self.minor}.{self.patch}"
        if self.prerelease:
            text += "-" + ".".join(self.prerelease)
        if self.build:
            text += "+" + ".".join(self.build)
        return text

    @property
    def core(self) -> tuple[int, int, int]:
        """The ``(major, minor, patch)`` triple."""
        return (self.major, self.minor, self.patch)


class BumpLevel(enum.IntEnum):
    """Size of a version bump, ordered from none to major."""

    NONE = 0
    PATCH = 1
    MINOR = 2
    MAJOR = 3


_TYPE_LEVELS: Final[dict[str, BumpLevel]] = {
    "feat": BumpLevel.MINOR,
    "fix": BumpLevel.PATCH,
    "perf": BumpLevel.PATCH,
}


@dataclass(frozen=True)
class ParsedCommit:
    """One Conventional Commits title and the bump it implies."""

    title: str
    type: str
    scope: str | None
    breaking: bool
    description: str
    level: BumpLevel


def parse_version(text: str) -> Version:
    """Parse ``MAJOR.MINOR.PATCH[-prerelease][+build]`` into a :class:`Version`."""
    if not isinstance(text, str):
        raise TypeError(f"version must be a str, not {type(text).__name__}")
    match = _VERSION_RE.fullmatch(text)
    if match is None:
        raise SemverBumpError(f"not a SemVer 2.0.0 version: {text!r}")
    pre = match.group("pre")
    build = match.group("build")
    return Version(
        int(match.group("major")),
        int(match.group("minor")),
        int(match.group("patch")),
        tuple(pre.split(".")) if pre else (),
        tuple(build.split(".")) if build else (),
    )


def parse_commit_title(title: str) -> ParsedCommit:
    """Parse one Conventional Commits title such as ``feat(api)!: drop v1``."""
    if not isinstance(title, str):
        raise TypeError(f"commit title must be a str, not {type(title).__name__}")
    match = _TITLE_RE.fullmatch(title)
    if match is None:
        raise SemverBumpError(f"malformed conventional commit title: {title!r}")
    desc = match.group("desc")
    if not desc.strip() or desc != desc.strip():
        raise SemverBumpError(f"commit description must be non-blank and unpadded: {title!r}")
    commit_type = match.group("type").lower()
    breaking = match.group("bang") is not None
    if breaking:
        level = BumpLevel.MAJOR
    else:
        level = _TYPE_LEVELS.get(commit_type, BumpLevel.NONE)
    return ParsedCommit(
        title=title,
        type=commit_type,
        scope=match.group("scope"),
        breaking=breaking,
        description=desc,
        level=level,
    )


def _as_titles(titles: object) -> list[str]:
    if not isinstance(titles, (list, tuple)):
        raise TypeError(f"titles must be a list or tuple, not {type(titles).__name__}")
    return list(titles)


def bump_level(titles: Sequence[str]) -> BumpLevel:
    """Return the highest bump implied by ``titles`` (NONE for an empty list)."""
    level = BumpLevel.NONE
    for title in _as_titles(titles):
        parsed = parse_commit_title(title)
        if parsed.level > level:
            level = parsed.level
    return level


def _coerce(current: Union[str, Version]) -> Version:
    if isinstance(current, Version):
        return current
    if isinstance(current, str):
        return parse_version(current)
    raise TypeError(f"current must be a str or Version, not {type(current).__name__}")


def _bump_core(cur: Version, level: BumpLevel) -> tuple[int, int, int]:
    major, minor, patch = cur.core
    pending = bool(cur.prerelease)
    if level is BumpLevel.MAJOR:
        if pending and minor == 0 and patch == 0:
            return (major, 0, 0)
        return (major + 1, 0, 0)
    if level is BumpLevel.MINOR:
        if pending and patch == 0:
            return (major, minor, 0)
        return (major, minor + 1, 0)
    if level is BumpLevel.PATCH:
        if pending:
            return (major, minor, patch)
        return (major, minor, patch + 1)
    return (major, minor, patch)


def _validate_label(label: object) -> str | None:
    if label is None:
        return None
    if not isinstance(label, str):
        raise TypeError(f"prerelease must be a str or None, not {type(label).__name__}")
    if not _LABEL_RE.fullmatch(label) or label.isdigit():
        raise SemverBumpError(f"invalid prerelease label: {label!r}")
    return label


def next_version(
    current: Union[str, Version],
    titles: Sequence[str],
    *,
    prerelease: str | None = None,
) -> Version:
    """Return the version that follows ``current`` after applying ``titles``.

    With no bump-worthy titles the current version is returned unchanged.
    When ``prerelease`` is given (for example ``"rc"``), the result is
    ``<core>-<prerelease>.1``, or the counter is incremented when ``current``
    is already a ``<prerelease>`` build of the same core.
    """
    cur = _coerce(current)
    label = _validate_label(prerelease)
    level = bump_level(titles)
    if level is BumpLevel.NONE:
        return cur
    core = _bump_core(cur, level)
    if label is None:
        return Version(*core)
    if cur.prerelease and cur.prerelease[0] == label and cur.core == core:
        last = cur.prerelease[-1]
        if last.isdigit() and len(cur.prerelease) > 1:
            pre = cur.prerelease[:-1] + (str(int(last) + 1),)
        else:
            pre = cur.prerelease + ("1",)
        return Version(*core, prerelease=pre)
    return Version(*core, prerelease=(label, "1"))


def sort_versions(versions: Sequence[Version]) -> tuple[Version, ...]:
    """Return ``versions`` in ascending SemVer precedence (stable for equal precedence)."""
    if not isinstance(versions, (list, tuple)):
        raise TypeError(f"versions must be a list or tuple, not {type(versions).__name__}")
    items = list(versions)
    for item in items:
        if not isinstance(item, Version):
            raise TypeError(f"versions items must be Version, not {type(item).__name__}")
    return tuple(sorted(items, key=lambda v: v._key()))
