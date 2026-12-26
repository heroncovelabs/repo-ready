"""Conventional Commits parser and deterministic SemVer changelog builder.

:func:`parse_commit` turns a raw commit message into a
:class:`ConventionalCommit` (``type(scope)!: subject`` header plus an optional
``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footer), or ``None`` when the
header does not follow the Conventional Commits format.

:func:`next_version` derives the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commit messages:

- a breaking change bumps the major version (minor while still on ``0.x``);
- a ``feat`` commit bumps the minor version;
- a ``fix`` or ``perf`` commit bumps the patch version;
- anything else (other types, non-conventional messages) does not bump.

:func:`render_release_notes` renders grouped Markdown in a fixed section order
(breaking changes, features, fixes, other changes).  Entries within a section
are sorted by scope and subject, so the output does not depend on the order of
the input commits.  Only the Python standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "MAJOR",
    "MINOR",
    "PATCH",
    "ConventionalCommit",
    "Release",
    "build_release",
    "bump_kind",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

MAJOR = "major"
MINOR = "minor"
PATCH = "patch"
_BUMP_RANK = {None: 0, PATCH: 1, MINOR: 2, MAJOR: 3}
_PATCH_TYPES = frozenset({"fix", "perf"})

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?"
    r": (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<text>.*)$")
_FOOTER_RE = re.compile(r"^(?:BREAKING[ -]CHANGE|[A-Za-z0-9-]+)(?:: | #)")
_VERSION_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_BREAKING_HEADING = "### ⚠ BREAKING CHANGES"
_FEATURES_HEADING = "### Features"
_FIXES_HEADING = "### Bug Fixes"
_OTHER_HEADING = "### Other Changes"


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed Conventional Commit message."""

    type: str
    scope: str | None
    subject: str
    breaking: bool
    breaking_description: str | None = None


@dataclass(frozen=True)
class Release:
    """The computed next version and its rendered release notes."""

    version: str
    bump: str | None
    notes: str


def parse_commit(message: str) -> ConventionalCommit | None:
    """Parse ``message``; return ``None`` if it is not a Conventional Commit."""
    lines = message.strip().splitlines()
    if not lines:
        return None
    match = _HEADER_RE.match(lines[0].strip())
    if match is None:
        return None
    scope = match.group("scope")
    description = _breaking_footer(lines[1:])
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or description is not None,
        breaking_description=description,
    )


def _breaking_footer(body_lines: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, including continuation lines."""
    for index, line in enumerate(body_lines):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("text").strip()]
        for follow in body_lines[index + 1 :]:
            if not follow.strip() or _FOOTER_RE.match(follow):
                break
            parts.append(follow.strip())
        return " ".join(part for part in parts if part)
    return None


def _parse_version(version: str) -> tuple[int, int, int]:
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(f"invalid base version: {version!r}")
    major, minor, patch = (int(part) for part in match.groups())
    return major, minor, patch


def _commit_bump(commit: ConventionalCommit | None, pre_1_0: bool) -> str | None:
    if commit is None:
        return None
    if commit.breaking:
        return MINOR if pre_1_0 else MAJOR
    if commit.type == "feat":
        return MINOR
    if commit.type in _PATCH_TYPES:
        return PATCH
    return None


def bump_kind(base_version: str, messages: Iterable[str]) -> str | None:
    """Return the strongest bump (``major``/``minor``/``patch``) or ``None``."""
    pre_1_0 = _parse_version(base_version)[0] == 0
    bumps = (_commit_bump(parse_commit(message), pre_1_0) for message in messages)
    return max(bumps, key=_BUMP_RANK.__getitem__, default=None)


def next_version(base_version: str, messages: Iterable[str]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version after ``base_version``."""
    major, minor, patch = _parse_version(base_version)
    bump = bump_kind(base_version, messages)
    if bump == MAJOR:
        return f"{major + 1}.0.0"
    if bump == MINOR:
        return f"{major}.{minor + 1}.0"
    if bump == PATCH:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _entry(scope: str | None, text: str) -> str:
    return f"- **{scope}:** {text}" if scope else f"- {text}"


def render_release_notes(
    version: str, messages: Iterable[str], date: str | None = None
) -> str:
    """Render grouped Markdown release notes for ``version``."""
    sections: dict[str, list[tuple[str, str]]] = {
        _BREAKING_HEADING: [],
        _FEATURES_HEADING: [],
        _FIXES_HEADING: [],
        _OTHER_HEADING: [],
    }
    for message in messages:
        commit = parse_commit(message)
        if commit is None:
            first_line = message.strip().partition("\n")[0].strip()
            if first_line:
                sections[_OTHER_HEADING].append(("", _entry(None, first_line)))
            continue
        if commit.breaking:
            heading = _BREAKING_HEADING
            text = commit.breaking_description or commit.subject
        else:
            heading = {"feat": _FEATURES_HEADING, "fix": _FIXES_HEADING}.get(
                commit.type, _OTHER_HEADING
            )
            text = commit.subject
        sections[heading].append((commit.scope or "", _entry(commit.scope, text)))

    title = f"## {version} ({date})" if date else f"## {version}"
    lines = [title]
    for heading, entries in sections.items():
        if entries:
            lines += ["", heading, ""]
            lines += [entry for _, entry in sorted(entries)]
    if len(lines) == 1:
        lines += ["", "_No changes._"]
    return "\n".join(lines) + "\n"


def build_release(
    base_version: str, messages: Iterable[str], date: str | None = None
) -> Release:
    """Compute the next version from ``base_version`` and render its notes."""
    commits = list(messages)
    version = next_version(base_version, commits)
    return Release(
        version=version,
        bump=bump_kind(base_version, commits),
        notes=render_release_notes(version, commits, date),
    )
