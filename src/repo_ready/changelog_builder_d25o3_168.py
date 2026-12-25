"""Conventional Commits parser and deterministic SemVer changelog builder.

:func:`parse_commit` turns a raw commit message into a :class:`Commit`.  A
conventional header looks like ``type(scope)!: subject``; the scope and the
``!`` marker are optional.  A ``BREAKING CHANGE:`` (or ``BREAKING-CHANGE:``)
footer also marks the commit as breaking and its text becomes the breaking
note.  Messages whose first line does not match are kept as non-conventional
commits so they still show up in the release notes.

:func:`next_version` computes the next ``MAJOR.MINOR.PATCH`` version:

- ``>= 1.0.0``: breaking -> major, ``feat`` -> minor, ``fix`` -> patch.
- ``0.y.z`` (pre-1.0): breaking -> minor, ``feat`` and ``fix`` -> patch, so
  a release never leaves 0.x implicitly.

Any other commit type, and non-conventional commits, do not bump the version.

:func:`render_release_notes` renders Markdown grouped into Breaking Changes,
Features, Fixes and Other Changes (in that order).  Empty sections are
omitted and entries within a section are sorted, so the output does not depend
on the order of the input commits.  Only the Python standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "Commit",
    "bump_level",
    "next_version",
    "parse_commit",
    "parse_version",
    "render_release_notes",
]

MAJOR = "major"
MINOR = "minor"
PATCH = "patch"
_BUMP_RANK = {None: 0, PATCH: 1, MINOR: 2, MAJOR: 3}

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<note>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9-]*: |[A-Za-z][A-Za-z0-9-]* #)")
_VERSION_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_SECTIONS = ("Breaking Changes", "Features", "Fixes", "Other Changes")


@dataclass(frozen=True)
class Commit:
    """One parsed commit message.

    For non-conventional commits ``type`` is empty, ``conventional`` is
    ``False`` and ``subject`` holds the first line of the message.
    """

    type: str
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_note: str | None = None
    conventional: bool = True


def parse_commit(message: str) -> Commit:
    """Parse a raw commit message into a :class:`Commit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(type="", scope=None, subject=header, conventional=False)
    note = _breaking_footer(lines[1:])
    scope = match.group("scope")
    return Commit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or note is not None,
        breaking_note=note or None,
    )


def _breaking_footer(lines: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, or ``None`` if absent.

    The footer value continues on following lines until a blank line or the
    next footer token.
    """
    for index, line in enumerate(lines):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("note").strip()]
        for follow in lines[index + 1 :]:
            if not follow.strip() or _FOOTER_TOKEN_RE.match(follow):
                break
            parts.append(follow.strip())
        return " ".join(part for part in parts if part)
    return None


def parse_version(version: str) -> tuple[int, int, int]:
    """Parse ``MAJOR.MINOR.PATCH`` (optionally ``v``-prefixed) into ints."""
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(f"invalid version: {version!r}")
    major, minor, patch = (int(part) for part in match.groups())
    return major, minor, patch


def _as_commits(commits: Iterable[str | Commit]) -> list[Commit]:
    return [c if isinstance(c, Commit) else parse_commit(c) for c in commits]


def _commit_bump(commit: Commit, pre_1_0: bool) -> str | None:
    if commit.breaking:
        return MINOR if pre_1_0 else MAJOR
    if commit.type == "feat":
        return PATCH if pre_1_0 else MINOR
    if commit.type == "fix":
        return PATCH
    return None


def bump_level(base: str, commits: Iterable[str | Commit]) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for no bump."""
    pre_1_0 = parse_version(base)[0] == 0
    levels = [_commit_bump(c, pre_1_0) for c in _as_commits(commits)]
    return max(levels, key=_BUMP_RANK.__getitem__, default=None)


def next_version(base: str, commits: Iterable[str | Commit]) -> str:
    """Compute the next version after ``base`` for ``commits``.

    Returns ``base`` (without any ``v`` prefix) when nothing warrants a bump.
    """
    major, minor, patch = parse_version(base)
    level = bump_level(base, commits)
    if level == MAJOR:
        return f"{major + 1}.0.0"
    if level == MINOR:
        return f"{major}.{minor + 1}.0"
    if level == PATCH:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _entry(commit: Commit, text: str, show_type: bool) -> str:
    prefix = f"**{commit.scope}:** " if commit.scope else ""
    suffix = f" ({commit.type})" if show_type and commit.type else ""
    return f"- {prefix}{text}{suffix}"


def _section(commit: Commit) -> str:
    if commit.breaking:
        return "Breaking Changes"
    if commit.type == "feat":
        return "Features"
    if commit.type == "fix":
        return "Fixes"
    return "Other Changes"


def render_release_notes(
    version: str, commits: Iterable[str | Commit], date: str | None = None
) -> str:
    """Render grouped Markdown release notes for ``version``."""
    title = f"## {version} ({date})" if date else f"## {version}"
    grouped: dict[str, list[str]] = {name: [] for name in _SECTIONS}
    for commit in _as_commits(commits):
        section = _section(commit)
        if section == "Breaking Changes":
            entry = _entry(commit, commit.breaking_note or commit.subject, True)
        else:
            entry = _entry(commit, commit.subject, section == "Other Changes")
        grouped[section].append(entry)

    lines = [title, ""]
    for name in _SECTIONS:
        if grouped[name]:
            lines += [f"### {name}", "", *sorted(grouped[name]), ""]
    if lines == [title, ""]:
        lines.append("_No notable changes._")
    return "\n".join(lines).rstrip("\n") + "\n"
