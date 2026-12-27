"""Build SemVer bumps and Markdown release notes from Conventional Commits.

Pure standard library.  :func:`parse_commit` turns one commit message into a
:class:`ConventionalCommit`; messages that do not follow the
``type(scope)!: subject`` header grammar are kept as non-conventional commits
so nothing is silently dropped.  A commit is breaking when its header carries
``!`` or any line after the header is a ``BREAKING CHANGE:`` (or
``BREAKING-CHANGE:``) footer.

:func:`next_version` bumps a ``MAJOR.MINOR.PATCH`` base version:

- breaking change -> major (minor while the base is ``0.x``),
- ``feat`` -> minor,
- ``fix`` or ``perf`` -> patch,
- anything else -> no bump; the base version is returned unchanged.

:func:`render_release_notes` groups commits into the :data:`SECTIONS` in that
order, keeping input order within each section, so identical inputs always
render identical Markdown.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "BREAKING",
    "FEATURES",
    "FIXES",
    "OTHER",
    "SECTIONS",
    "ConventionalCommit",
    "bump_level",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

#: Release note sections, in render order.
BREAKING = "Breaking Changes"
FEATURES = "Features"
FIXES = "Bug Fixes"
OTHER = "Other Changes"
SECTIONS: tuple[str, ...] = (BREAKING, FEATURES, FIXES, OTHER)

_HEADER = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?"
    r": (?P<subject>\S.*)$"
)
_BREAKING_FOOTER = re.compile(r"^BREAKING[ -]CHANGE: *(?P<note>.*)$")
_VERSION = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_MAJOR, _MINOR, _PATCH = "major", "minor", "patch"
_PATCH_TYPES = frozenset({"fix", "perf"})


@dataclass(frozen=True)
class ConventionalCommit:
    """One parsed commit message.

    ``type`` is lower-cased and ``scope`` is ``None`` when absent.  For a
    non-conventional message ``conventional`` is ``False``, ``type`` is empty
    and ``subject`` is the message's first line.  ``breaking_note`` holds the
    text of the ``BREAKING CHANGE`` footer, if any.
    """

    type: str
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_note: str | None = None
    conventional: bool = True


def parse_commit(message: str) -> ConventionalCommit:
    """Parse ``message`` into a :class:`ConventionalCommit`.

    Raises:
        TypeError: When ``message`` is not a string.
        ValueError: When ``message`` is blank.
    """
    if not isinstance(message, str):
        raise TypeError(f"commit message must be a string, got {type(message).__name__}")
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message must not be blank")
    header = lines[0].strip()
    match = _HEADER.match(header)
    if match is None:
        return ConventionalCommit(type="", scope=None, subject=header, conventional=False)

    footer = next(
        (found for line in lines[1:] if (found := _BREAKING_FOOTER.match(line.strip()))), None
    )
    scope = match.group("scope")
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope is not None else None,
        subject=match.group("subject").strip(),
        breaking=match.group("bang") is not None or footer is not None,
        breaking_note=(footer.group("note").strip() or None) if footer is not None else None,
    )


def _parse_all(commits: Iterable[str | ConventionalCommit]) -> list[ConventionalCommit]:
    return [c if isinstance(c, ConventionalCommit) else parse_commit(c) for c in commits]


def bump_level(commits: Iterable[str | ConventionalCommit]) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for ``commits``."""
    level = None
    for commit in _parse_all(commits):
        if commit.breaking:
            return _MAJOR
        if commit.type == "feat":
            level = _MINOR
        elif commit.type in _PATCH_TYPES and level is None:
            level = _PATCH
    return level


def next_version(base: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Return the version that follows ``base`` once ``commits`` are released.

    While ``base`` is ``0.x`` a breaking change bumps the minor version, since
    SemVer reserves ``1.0.0`` for the first stable API.

    Raises:
        ValueError: When ``base`` is not a ``MAJOR.MINOR.PATCH`` version.
    """
    match = _VERSION.match(base) if isinstance(base, str) else None
    if match is None:
        raise ValueError(f"base version must be MAJOR.MINOR.PATCH, got {base!r}")
    major, minor, patch = (int(part) for part in match.groups())
    level = bump_level(commits)
    if level == _MAJOR and major == 0:
        level = _MINOR
    if level == _MAJOR:
        return f"{major + 1}.0.0"
    if level == _MINOR:
        return f"{major}.{minor + 1}.0"
    if level == _PATCH:
        return f"{major}.{minor}.{patch + 1}"
    return base


def _section(commit: ConventionalCommit) -> str:
    if commit.breaking:
        return BREAKING
    if commit.type == "feat":
        return FEATURES
    if commit.type == "fix":
        return FIXES
    return OTHER


def _entry(commit: ConventionalCommit, section: str) -> str:
    if not commit.conventional:
        return f"- {commit.subject}"
    if section == OTHER:
        scope = f"({commit.scope})" if commit.scope else ""
        return f"- {commit.type}{scope}: {commit.subject}"
    prefix = f"**{commit.scope}:** " if commit.scope else ""
    text = f"- {prefix}{commit.subject}"
    if commit.breaking_note and commit.breaking_note != commit.subject:
        text += f" ({commit.breaking_note})"
    return text


def render_release_notes(version: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Render Markdown release notes for ``version`` built from ``commits``.

    Empty sections are omitted; with no commits at all the notes say so.
    """
    grouped: dict[str, list[str]] = {section: [] for section in SECTIONS}
    for commit in _parse_all(commits):
        section = _section(commit)
        grouped[section].append(_entry(commit, section))

    lines = [f"## {version}"]
    for section in SECTIONS:
        if grouped[section]:
            lines += ["", f"### {section}", ""]
            lines += grouped[section]
    if len(lines) == 1:
        lines += ["", "_No changes._"]
    return "\n".join(lines) + "\n"
