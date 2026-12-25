"""Conventional Commits parser and deterministic SemVer changelog builder.

``parse_commit`` turns a full commit message into a :class:`Commit`,
``next_version`` derives the next semantic version from a base version and a
list of commits, and ``render_release_notes`` renders grouped Markdown.

A message whose header is not ``type(scope)!: subject`` is kept as a
non-conventional commit (``type`` is ``None``): it is listed under Other
Changes and counts as a patch change.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = ["Commit", "next_version", "parse_commit", "render_release_notes"]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()]*)\))?"
    r"(?P<bang>!)?"
    r":[ \t]+(?P<subject>\S.*)$"
)
# A git trailer style footer: ``Token: value``, ``Token #value`` or the
# upper-case ``BREAKING CHANGE: value`` (the only token allowed a space).
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING CHANGE|[A-Za-z][A-Za-z0-9-]*)(?::(?:[ \t]+|$)| #)(?P<value>.*)$"
)
_BREAKING_TOKENS = frozenset({"BREAKING CHANGE", "BREAKING-CHANGE"})
_SEMVER_RE = re.compile(
    r"v?(?P<major>0|[1-9][0-9]*)\.(?P<minor>0|[1-9][0-9]*)\.(?P<patch>0|[1-9][0-9]*)"
    r"(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?"
)

_FIX_TYPES = frozenset({"fix", "perf"})
_GROUP_TITLES = ("Breaking Changes", "Features", "Fixes", "Other Changes")


@dataclass(frozen=True)
class Commit:
    """One parsed commit message.

    ``type`` is lower-cased, or ``None`` for a non-conventional commit, in
    which case ``subject`` is the whole header line.  ``scope`` is ``None``
    when absent or blank.  ``breaking`` is true for a ``!`` marker or a
    ``BREAKING CHANGE`` footer, and ``breaking_note`` holds the footer text.
    """

    type: str | None
    subject: str
    scope: str | None = None
    breaking: bool = False
    breaking_note: str | None = None


def parse_commit(message: str) -> Commit:
    """Parse one full commit ``message`` (header, body and footers).

    The ``BREAKING CHANGE`` (or ``BREAKING-CHANGE``) footer is recognised only
    in the footer section, which starts at the first footer line following a
    blank line.  It is honoured for non-conventional headers too, so that a
    declared breaking change is never lost.

    Raises ``TypeError`` if ``message`` is not a string and ``ValueError`` if
    it is blank.
    """
    if not isinstance(message, str):
        raise TypeError(f"commit message must be a str, got {type(message).__name__}")
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message must not be blank")
    header = lines[0].strip()
    breaking, note = _breaking_footer(lines[1:])
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(type=None, subject=header, breaking=breaking, breaking_note=note)
    return Commit(
        type=match.group("type").lower(),
        subject=match.group("subject").strip(),
        scope=(match.group("scope") or "").strip() or None,
        breaking=breaking or match.group("bang") is not None,
        breaking_note=note,
    )


def next_version(base_version: str, commits: Iterable[str | Commit]) -> str:
    """Return the ``MAJOR.MINOR.PATCH`` version that follows ``base_version``.

    From 1.0.0 on, a breaking commit bumps major, otherwise a ``feat`` bumps
    minor, otherwise any commit bumps patch.  Before 1.0.0 (major ``0``) both
    breaking commits and features bump minor, and 1.0.0 is never reached
    automatically.  With no commits the version is not bumped.  A leading
    ``v`` and pre-release or build metadata are accepted and dropped.

    Raises ``ValueError`` for an invalid version or blank message and
    ``TypeError`` for wrongly typed arguments.
    """
    major, minor, patch = _parse_version(base_version)
    parsed = _parse_all(commits)
    breaking = any(commit.breaking for commit in parsed)
    if breaking and major > 0:
        return f"{major + 1}.0.0"
    if breaking or any(commit.type == "feat" for commit in parsed):
        return f"{major}.{minor + 1}.0"
    if parsed:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def render_release_notes(version: str, commits: Iterable[str | Commit]) -> str:
    """Render Markdown release notes for ``version``.

    Groups appear as Breaking Changes, Features, Fixes (``fix`` and ``perf``)
    and Other Changes; empty groups are omitted and commits keep their input
    order within a group.  Each commit is listed once.  The heading shows the
    normalised ``MAJOR.MINOR.PATCH`` plus any pre-release or build metadata.

    Raises the same errors as :func:`next_version`.
    """
    _parse_version(version)
    grouped: dict[str, list[Commit]] = {title: [] for title in _GROUP_TITLES}
    for commit in _parse_all(commits):
        grouped[_group(commit)].append(commit)

    lines = [f"## {version.strip().removeprefix('v')}", ""]
    if not any(grouped.values()):
        lines.append("_No notable changes._")
    for title in _GROUP_TITLES:
        if not grouped[title]:
            continue
        lines += [f"### {title}", ""]
        for commit in grouped[title]:
            lines += _render_commit(commit)
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def _breaking_footer(lines: list[str]) -> tuple[bool, str | None]:
    in_footers = False
    collecting = False
    breaking = False
    previous_blank = False
    note: list[str] = []
    for line in lines:
        match = _FOOTER_RE.match(line.rstrip())
        if match and (in_footers or previous_blank):
            in_footers = True
            collecting = match.group("token") in _BREAKING_TOKENS
            if collecting:
                breaking = True
                note.append(match.group("value"))
        elif collecting:
            note.append(line)
        previous_blank = not line.strip()
    return breaking, _one_line(" ".join(note)) or None


def _parse_version(version: str) -> tuple[int, int, int]:
    if not isinstance(version, str):
        raise TypeError(f"version must be a str, got {type(version).__name__}")
    match = _SEMVER_RE.fullmatch(version.strip())
    if match is None:
        raise ValueError(f"not a semantic version: {version!r}")
    return int(match["major"]), int(match["minor"]), int(match["patch"])


def _parse_all(commits: Iterable[str | Commit]) -> list[Commit]:
    if isinstance(commits, str):
        raise TypeError("commits must be an iterable of commits, not a single str")
    return [item if isinstance(item, Commit) else parse_commit(item) for item in commits]


def _group(commit: Commit) -> str:
    if commit.breaking:
        return "Breaking Changes"
    if commit.type == "feat":
        return "Features"
    if commit.type in _FIX_TYPES:
        return "Fixes"
    return "Other Changes"


def _render_commit(commit: Commit) -> list[str]:
    subject = _one_line(commit.subject)
    if commit.scope:
        subject = f"**{_one_line(commit.scope)}:** {subject}"
    lines = [f"- {subject}"]
    if commit.breaking_note:
        lines.append(f"  - {_one_line(commit.breaking_note)}")
    return lines


def _one_line(text: str) -> str:
    return " ".join(text.split())
