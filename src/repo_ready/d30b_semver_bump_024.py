"""Compute next SemVer 2.0.0 versions from conventional commit titles.

Pure standard library. Public API:

- ``Version``: frozen, validated SemVer 2.0.0 version with total ordering.
- ``parse_version(text)``: strict parser for ``MAJOR.MINOR.PATCH[-pre]``.
- ``parse_conventional_title(title)``: parse ``type(scope)!: description``;
  returns ``None`` for well-formed text that is not a conventional title.
- ``analyze_titles(titles)``: returns a ``BumpAnalysis`` with the bump level,
  the parsed commits and the ignored titles (both in input order).
- ``bump_level(titles)``: ``"major"``, ``"minor"``, ``"patch"`` or ``None``.
- ``next_version(current, titles, prerelease=None)``: the next ``Version`` or
  ``None`` when no commit warrants a release.

Bump rules: a breaking change (``!`` after type/scope) gives ``major``;
``feat`` gives ``minor``; ``fix`` and ``perf`` give ``patch``; any other type
gives no bump. The result does not depend on the order of the titles.

Prerelease rules (npm-compatible): when ``current`` is a prerelease whose core
already equals the target core for the bump, the core is kept and only the
prerelease is dropped (``1.2.0-rc.1`` + fix -> ``1.2.0``). With ``prerelease``
set to a label such as ``"rc"``, the result is ``<core>-rc.1``; when ``current``
already is ``<core>-rc.N`` on the same core, it becomes ``<core>-rc.N+1``.

Errors: wrong argument types raise ``TypeError``. Malformed values (bad
version text, empty titles, invalid prerelease labels, out-of-range numbers)
raise ``SemverBumpError``, a ``ValueError`` subclass.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Optional

__all__ = [
    "BumpAnalysis",
    "ConventionalTitle",
    "SemverBumpError",
    "Version",
    "analyze_titles",
    "bump_level",
    "next_version",
    "parse_conventional_title",
    "parse_version",
]


class SemverBumpError(ValueError):
    """Raised for malformed versions, titles or prerelease labels."""


_NUMERIC_ID = r"0|[1-9][0-9]*"
_ALNUM_ID = r"(?=[0-9-]*[A-Za-z-])[0-9A-Za-z-]+"
_PRE_ID = rf"(?:{_NUMERIC_ID}|{_ALNUM_ID})"
_VERSION_RE = re.compile(
    rf"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(?:-({_PRE_ID}(?:\.{_PRE_ID})*))?"
)
_LABEL_RE = re.compile(rf"{_PRE_ID}(?:\.{_PRE_ID})*")
_TITLE_RE = re.compile(
    r"(?P<type>[A-Za-z]+)(?:\((?P<scope>[^()\r\n]+)\))?(?P<bang>!)?: (?P<desc>\S(?:[^\r\n]*\S)?)"
)
_LEVELS = ("patch", "minor", "major")
_TYPE_LEVEL = {"feat": "minor", "fix": "patch", "perf": "patch"}


def _check_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    if value < 0:
        raise SemverBumpError(f"{name} must be non-negative, got {value}")
    return value


@dataclass(frozen=True)
class Version:
    """A SemVer 2.0.0 version. ``prerelease`` is a tuple of identifiers."""

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _check_int("major", self.major)
        _check_int("minor", self.minor)
        _check_int("patch", self.patch)
        if not isinstance(self.prerelease, (tuple, list)):
            raise TypeError(f"prerelease must be a tuple of str, not {type(self.prerelease).__name__}")
        pre = tuple(self.prerelease)
        for ident in pre:
            if not isinstance(ident, str):
                raise TypeError(f"prerelease identifiers must be str, not {type(ident).__name__}")
        text = ".".join(pre)
        if pre and not _LABEL_RE.fullmatch(text):
            raise SemverBumpError(f"invalid prerelease: {text!r}")
        object.__setattr__(self, "prerelease", pre)

    @property
    def core(self) -> tuple[int, int, int]:
        return (self.major, self.minor, self.patch)

    def _sort_key(self) -> tuple:
        if not self.prerelease:
            return (self.core, 1)
        ids = tuple((0, int(i), "") if i.isdigit() else (1, 0, i) for i in self.prerelease)
        return (self.core, 0, ids)

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._sort_key() < other._sort_key()

    def __le__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._sort_key() <= other._sort_key()

    def __gt__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._sort_key() > other._sort_key()

    def __ge__(self, other: object) -> bool:
        if not isinstance(other, Version):
            return NotImplemented
        return self._sort_key() >= other._sort_key()

    def __str__(self) -> str:
        base = f"{self.major}.{self.minor}.{self.patch}"
        return f"{base}-{'.'.join(self.prerelease)}" if self.prerelease else base


def parse_version(text: object) -> Version:
    """Parse ``MAJOR.MINOR.PATCH`` with an optional ``-prerelease`` suffix."""
    if not isinstance(text, str):
        raise TypeError(f"version must be a str, not {type(text).__name__}")
    match = _VERSION_RE.fullmatch(text)
    if match is None:
        raise SemverBumpError(f"not a SemVer 2.0.0 version: {text!r}")
    major, minor, patch = (int(part) for part in match.group(1, 2, 3))
    pre = tuple(match.group(4).split(".")) if match.group(4) else ()
    return Version(major, minor, patch, pre)


@dataclass(frozen=True)
class ConventionalTitle:
    """A parsed conventional commit title."""

    type: str
    scope: Optional[str]
    breaking: bool
    description: str

    @property
    def level(self) -> Optional[str]:
        if self.breaking:
            return "major"
        return _TYPE_LEVEL.get(self.type)


def parse_conventional_title(title: object) -> Optional[ConventionalTitle]:
    """Parse ``type(scope)!: description``.

    Returns ``None`` for well-formed text that is not a conventional title.
    Raises ``TypeError`` for non-strings and ``SemverBumpError`` for empty or
    whitespace-only titles.
    """
    if not isinstance(title, str):
        raise TypeError(f"title must be a str, not {type(title).__name__}")
    if not title.strip():
        raise SemverBumpError("commit title must not be empty")
    match = _TITLE_RE.fullmatch(title)
    if match is None:
        return None
    return ConventionalTitle(
        type=match.group("type").lower(),
        scope=match.group("scope"),
        breaking=match.group("bang") is not None,
        description=match.group("desc"),
    )


@dataclass(frozen=True)
class BumpAnalysis:
    """Result of ``analyze_titles``; tuples keep input order."""

    level: Optional[str]
    commits: tuple[ConventionalTitle, ...]
    ignored: tuple[str, ...]


def analyze_titles(titles: Iterable[str]) -> BumpAnalysis:
    """Parse every title and determine the highest bump level they imply."""
    if isinstance(titles, (str, bytes)) or not isinstance(titles, Iterable):
        raise TypeError("titles must be an iterable of str, not " + type(titles).__name__)
    commits: list[ConventionalTitle] = []
    ignored: list[str] = []
    for title in titles:
        parsed = parse_conventional_title(title)
        if parsed is None:
            ignored.append(title)
        else:
            commits.append(parsed)
    best: Optional[str] = None
    for commit in commits:
        level = commit.level
        if level is not None and (best is None or _LEVELS.index(level) > _LEVELS.index(best)):
            best = level
    return BumpAnalysis(level=best, commits=tuple(commits), ignored=tuple(ignored))


def bump_level(titles: Iterable[str]) -> Optional[str]:
    """Return the highest bump level implied by ``titles`` (or ``None``)."""
    return analyze_titles(titles).level


def _target_core(current: Version, level: str) -> tuple[int, int, int]:
    major, minor, patch = current.core
    pre = bool(current.prerelease)
    if level == "major":
        if pre and minor == 0 and patch == 0:
            return (major, 0, 0)
        return (major + 1, 0, 0)
    if level == "minor":
        if pre and patch == 0:
            return (major, minor, 0)
        return (major, minor + 1, 0)
    if pre:
        return (major, minor, patch)
    return (major, minor, patch + 1)


def _coerce_current(current: object) -> Version:
    if isinstance(current, Version):
        return current
    return parse_version(current)


def _coerce_label(prerelease: object) -> tuple[str, ...]:
    if not isinstance(prerelease, str):
        raise TypeError(f"prerelease must be a str or None, not {type(prerelease).__name__}")
    if not _LABEL_RE.fullmatch(prerelease):
        raise SemverBumpError(f"invalid prerelease label: {prerelease!r}")
    label = tuple(prerelease.split("."))
    if label[-1].isdigit():
        raise SemverBumpError("prerelease label must not end with a number; the counter is automatic")
    return label


def next_version(
    current: Version | str,
    titles: Iterable[str],
    prerelease: Optional[str] = None,
) -> Optional[Version]:
    """Return the next version implied by ``titles``, or ``None`` if none apply.

    ``current`` may be a ``Version`` or SemVer text. ``prerelease`` is an
    optional label (for example ``"rc"`` or ``"beta"``) that makes the result
    a prerelease.
    """
    base = _coerce_current(current)
    label = None if prerelease is None else _coerce_label(prerelease)
    level = bump_level(titles)
    if level is None:
        return None
    core = _target_core(base, level)
    if label is None:
        return Version(*core)
    same_core = core == base.core
    if (
        same_core
        and base.prerelease
        and base.prerelease[-1].isdigit()
        and base.prerelease[:-1] == label
    ):
        counter = int(base.prerelease[-1]) + 1
    else:
        counter = 1
    return Version(*core, prerelease=label + (str(counter),))
