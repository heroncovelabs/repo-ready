"""Compute the next SemVer 2.0.0 version from Conventional Commit titles.

Pure standard library (variant d28f-064).

Public API:

- ``SemVer``: an immutable, validated version (``MAJOR.MINOR.PATCH`` with
  optional prerelease and build identifiers). ``SemVer.parse`` reads strict
  SemVer text.
- ``ConventionalTitle``: one parsed title ``type(scope)!: description``.
  ``level`` maps it to ``major`` (``!`` marker), ``minor`` (``feat``),
  ``patch`` (``fix``/``perf``) or ``none`` (every other type).
- ``parse_conventional_title``: parse a single title. Returns ``None`` for a
  well-formed single-line string that is not a Conventional Commit title.
- ``next_version``: bump a current version from many titles. Returns a
  ``BumpResult``.

Rules:

- The bump level is the highest level among the conventional titles.
- A title that is not conventional (for example ``Update README``) is skipped
  and listed in ``BumpResult.ignored`` in input order.
- Prerelease current versions follow the usual SemVer release rules: a
  ``major``/``minor``/``patch`` bump whose target is already the core of the
  current prerelease releases that core (``1.0.0-rc.1`` + breaking -> ``1.0.0``,
  ``1.2.0-rc.1`` + feat -> ``1.2.0``, ``1.2.1-rc.1`` + fix -> ``1.2.1``).
- ``prerelease=<label>`` produces ``X.Y.Z-<label>.1``, or increments the number
  of an existing ``<label>.N`` prerelease that already targets the same core.
- Build metadata is accepted on input and dropped from the output.
- Output is independent of the order of the titles: ``BumpResult.changes`` is
  sorted by level (highest first), then type, scope, and description.

Malformed records (non-strings, empty or blank strings, surrounding whitespace,
embedded line breaks or control characters, invalid version text, invalid
prerelease labels) raise ``SemverBumpError`` (a ``ValueError``) or ``TypeError``
for values of the wrong type.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable

__all__ = [
    "BumpResult",
    "ConventionalTitle",
    "SemVer",
    "SemverBumpError",
    "LEVELS",
    "next_version",
    "parse_conventional_title",
]

LEVELS = ("none", "patch", "minor", "major")
_LEVEL_RANK = {name: rank for rank, name in enumerate(LEVELS)}
_PATCH_TYPES = frozenset({"fix", "perf"})

_NUMERIC_ID = r"(?:0|[1-9][0-9]*)"
_ALNUM_ID = r"[0-9]*[A-Za-z-][0-9A-Za-z-]*"
_CORE_RE = re.compile(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)")
_PRE_ID_RE = re.compile(rf"(?:{_NUMERIC_ID}|{_ALNUM_ID})")
_BUILD_ID_RE = re.compile(r"[0-9A-Za-z-]+")
_SEMVER_RE = re.compile(
    rf"(?P<core>{_CORE_RE.pattern})"
    rf"(?:-(?P<pre>{_PRE_ID_RE.pattern}(?:\.{_PRE_ID_RE.pattern})*))?"
    rf"(?:\+(?P<build>{_BUILD_ID_RE.pattern}(?:\.{_BUILD_ID_RE.pattern})*))?"
)
_TITLE_RE = re.compile(
    r"(?P<type>[a-z]+)"
    r"(?:\((?P<scope>[^()]+)\))?"
    r"(?P<bang>!)?"
    r": "
    r"(?P<desc>\S(?:.*\S)?)"
)
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")


class SemverBumpError(ValueError):
    """Raised when a version, title, or label is malformed."""


def _check_text(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, not {type(value).__name__}")
    if not value.strip():
        raise SemverBumpError(f"{name} must not be empty or blank")
    if value != value.strip():
        raise SemverBumpError(f"{name} must not have surrounding whitespace: {value!r}")
    if _CONTROL_RE.search(value):
        raise SemverBumpError(f"{name} must be a single line without control characters")
    return value


def _check_identifiers(value: object, name: str, pattern: re.Pattern[str]) -> tuple[str, ...]:
    if not isinstance(value, tuple):
        raise TypeError(f"{name} must be a tuple of str, not {type(value).__name__}")
    for item in value:
        if not isinstance(item, str):
            raise TypeError(f"{name} items must be str, not {type(item).__name__}")
        if pattern.fullmatch(item) is None:
            raise SemverBumpError(f"invalid {name} identifier: {item!r}")
    return value


@dataclass(frozen=True)
class SemVer:
    """An immutable SemVer 2.0.0 version.

    ``prerelease`` and ``build`` are tuples of dot-separated identifiers. An
    empty tuple means the field is absent.
    """

    major: int
    minor: int
    patch: int
    prerelease: tuple[str, ...] = ()
    build: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for name in ("major", "minor", "patch"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{name} must be an int, not {type(value).__name__}")
            if value < 0:
                raise SemverBumpError(f"{name} must be >= 0, got {value}")
        _check_identifiers(self.prerelease, "prerelease", _PRE_ID_RE)
        _check_identifiers(self.build, "build", _BUILD_ID_RE)

    @classmethod
    def parse(cls, text: str) -> "SemVer":
        """Parse strict SemVer text such as ``1.2.3-rc.1+build.5``."""
        _check_text(text, "version")
        match = _SEMVER_RE.fullmatch(text)
        if match is None:
            raise SemverBumpError(f"not a SemVer 2.0.0 version: {text!r}")
        major, minor, patch = (int(part) for part in _CORE_RE.fullmatch(match.group("core")).groups())
        pre = tuple(match.group("pre").split(".")) if match.group("pre") else ()
        build = tuple(match.group("build").split(".")) if match.group("build") else ()
        return cls(major, minor, patch, pre, build)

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
class ConventionalTitle:
    """One parsed Conventional Commit title."""

    type: str
    scope: str | None
    breaking: bool
    description: str

    @property
    def level(self) -> str:
        """Bump level this title requests: major, minor, patch, or none."""
        if self.breaking:
            return "major"
        if self.type == "feat":
            return "minor"
        if self.type in _PATCH_TYPES:
            return "patch"
        return "none"


def parse_conventional_title(title: str) -> ConventionalTitle | None:
    """Parse ``type(scope)!: description``.

    Returns ``None`` when the single-line string is not a Conventional Commit
    title. Raises ``TypeError``/``SemverBumpError`` for malformed records.
    """
    _check_text(title, "title")
    match = _TITLE_RE.fullmatch(title)
    if match is None:
        return None
    scope = match.group("scope")
    if scope is not None and (not scope.strip() or scope != scope.strip()):
        return None
    return ConventionalTitle(
        type=match.group("type"),
        scope=scope,
        breaking=match.group("bang") is not None,
        description=match.group("desc"),
    )


@dataclass(frozen=True)
class BumpResult:
    """Outcome of ``next_version``."""

    current: SemVer
    next: SemVer
    level: str
    changes: tuple[ConventionalTitle, ...] = field(default=())
    ignored: tuple[str, ...] = field(default=())


def _change_key(change: ConventionalTitle) -> tuple[int, str, str, str]:
    return (-_LEVEL_RANK[change.level], change.type, change.scope or "", change.description)


def _release_core(current: SemVer, level: str) -> tuple[int, int, int]:
    major, minor, patch = current.core
    if not current.prerelease:
        if level == "major":
            return (major + 1, 0, 0)
        if level == "minor":
            return (major, minor + 1, 0)
        return (major, minor, patch + 1)
    # A prerelease already targets its core, so a bump that the core already
    # satisfies releases that core unchanged.
    if level == "major":
        return (major, minor, patch) if (minor, patch) == (0, 0) else (major + 1, 0, 0)
    if level == "minor":
        return (major, minor, patch) if patch == 0 else (major, minor + 1, 0)
    return (major, minor, patch)


def _validate_label(label: object) -> str | None:
    if label is None:
        return None
    label = _check_text(label, "prerelease")
    if _PRE_ID_RE.fullmatch(label) is None or label.isdigit():
        raise SemverBumpError(f"invalid prerelease label: {label!r}")
    return label


def next_version(
    current: SemVer | str,
    titles: Iterable[str],
    *,
    prerelease: str | None = None,
) -> BumpResult:
    """Return the next version implied by ``titles``.

    ``current`` is a ``SemVer`` or SemVer text. ``titles`` is an iterable of
    commit title strings (a single string is rejected). ``prerelease`` is an
    optional single identifier such as ``"rc"``. When no title requests a bump,
    ``next`` equals ``current`` without build metadata and the level is
    ``"none"``.
    """
    if isinstance(current, str):
        current = SemVer.parse(current)
    elif not isinstance(current, SemVer):
        raise TypeError(f"current must be a SemVer or str, not {type(current).__name__}")
    if isinstance(titles, (str, bytes)):
        raise TypeError("titles must be an iterable of str, not a single string")
    if titles is None:
        raise TypeError("titles must be an iterable of str, not None")
    label = _validate_label(prerelease)

    items = list(titles)
    for item in items:
        if not isinstance(item, str):
            raise TypeError(f"each title must be a str, not {type(item).__name__}")

    changes: list[ConventionalTitle] = []
    ignored: list[str] = []
    for item in items:
        parsed = parse_conventional_title(item)
        if parsed is None:
            ignored.append(item)
        else:
            changes.append(parsed)
    changes.sort(key=_change_key)

    level = max((change.level for change in changes), key=_LEVEL_RANK.__getitem__, default="none")
    if level == "none":
        result_next = SemVer(*current.core, current.prerelease)
        return BumpResult(current, result_next, "none", tuple(changes), tuple(ignored))

    core = _release_core(current, level)
    if label is None:
        result_next = SemVer(*core)
    else:
        same_core = core == current.core
        if (
            same_core
            and len(current.prerelease) == 2
            and current.prerelease[0] == label
            and current.prerelease[1].isdigit()
        ):
            number = int(current.prerelease[1]) + 1
        else:
            number = 1
        result_next = SemVer(*core, (label, str(number)))
    return BumpResult(current, result_next, level, tuple(changes), tuple(ignored))
