"""Parse Conventional Commits and build the next SemVer release from them.

Pure standard library.

- :func:`parse_commit` turns a raw commit message into a :class:`Commit`.  A
  header of the form ``type(scope)!: subject`` is conventional; the scope and
  ``!`` are optional.  A ``BREAKING CHANGE:`` (or ``BREAKING-CHANGE:``) footer
  also marks the commit as breaking and its text becomes the breaking note.
  Messages that do not match keep their first line as the subject and are
  flagged ``conventional=False``.
- :func:`bump_level` and :func:`next_version` derive the release bump: any
  breaking change is ``major``, a ``feat`` is ``minor`` and a ``fix`` is
  ``patch``.  Before 1.0.0 every bump shifts down one level (breaking bumps
  the minor version, ``feat`` and ``fix`` bump the patch version), following
  the SemVer rule that ``0.y.z`` carries no stability promise.
- :func:`render_release_notes` renders grouped Markdown: breaking changes,
  features, fixes, then other changes.  Entries are sorted by scope and
  subject, so the output does not depend on commit order.
- :func:`build_release` combines all of the above.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

__all__ = [
    "MAJOR",
    "MINOR",
    "PATCH",
    "SECTIONS",
    "Commit",
    "Release",
    "build_release",
    "bump_level",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

MAJOR = "major"
MINOR = "minor"
PATCH = "patch"
_BUMP_RANK = {MAJOR: 3, MINOR: 2, PATCH: 1}

#: Release-notes section titles, in render order.
SECTIONS: tuple[str, ...] = ("Breaking Changes", "Features", "Bug Fixes", "Other Changes")

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][\w-]*)(?:\((?P<scope>[^()\s]+)\))?(?P<bang>!)?: +(?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: *(?P<note>.*)$")
_FOOTER_RE = re.compile(r"^(?:[\w-]+: |[\w-]+ #|BREAKING[ -]CHANGE: )")
_VERSION_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")


@dataclass(frozen=True)
class Commit:
    """One parsed commit message.

    ``type`` is lower-cased and empty for non-conventional messages;
    ``breaking_note`` holds the ``BREAKING CHANGE`` footer text, if any.
    """

    type: str
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_note: str | None = None
    conventional: bool = True


@dataclass(frozen=True)
class Release:
    """The computed release: next ``version``, its ``bump`` and Markdown ``notes``.

    ``bump`` is the level the commits call for, before the pre-1.0 shift.
    """

    version: str
    bump: str | None
    notes: str


def parse_commit(message: str) -> Commit:
    """Parse one commit ``message`` into a :class:`Commit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(type="", scope=None, subject=header, conventional=False)

    note = _breaking_note(lines[1:])
    return Commit(
        type=match["type"].lower(),
        scope=match["scope"],
        subject=match["subject"].strip(),
        breaking=bool(match["bang"]) or note is not None,
        breaking_note=note,
    )


def _breaking_note(body: Sequence[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text in ``body``, or ``None``.

    The note continues over following lines until a blank line or another
    footer starts.
    """
    for index, line in enumerate(body):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match["note"].strip()]
        for continuation in body[index + 1 :]:
            if not continuation.strip() or _FOOTER_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def bump_level(commits: Iterable[Commit]) -> str | None:
    """Return the highest bump (``major``/``minor``/``patch``) the commits need.

    Returns ``None`` when no commit warrants a release.
    """
    best: str | None = None
    for commit in commits:
        level = _commit_bump(commit)
        if level is not None and (best is None or _BUMP_RANK[level] > _BUMP_RANK[best]):
            best = level
    return best


def _commit_bump(commit: Commit) -> str | None:
    if not commit.conventional:
        return None
    if commit.breaking:
        return MAJOR
    if commit.type == "feat":
        return MINOR
    if commit.type == "fix":
        return PATCH
    return None


def next_version(base_version: str, commits: Iterable[Commit]) -> str:
    """Return the version following ``base_version`` (``X.Y.Z``) for ``commits``.

    The base version is returned unchanged when no commit warrants a release.
    Raises :class:`ValueError` for a base version that is not ``X.Y.Z``.
    """
    return _apply_bump(base_version, bump_level(commits))


def _apply_bump(base_version: str, level: str | None) -> str:
    match = _VERSION_RE.match(base_version)
    if match is None:
        raise ValueError(f"invalid base version: {base_version!r}")
    major, minor, patch = (int(part) for part in match.groups())

    if major == 0 and level is not None:
        level = MINOR if level == MAJOR else PATCH
    if level == MAJOR:
        return f"{major + 1}.0.0"
    if level == MINOR:
        return f"{major}.{minor + 1}.0"
    if level == PATCH:
        return f"{major}.{minor}.{patch + 1}"
    return base_version


def render_release_notes(version: str, commits: Iterable[Commit], date: str | None = None) -> str:
    """Render grouped Markdown release notes for ``version``.

    Breaking commits are listed only under breaking changes; empty sections
    are omitted.
    """
    sections: dict[str, list[Commit]] = {title: [] for title in SECTIONS}
    for commit in commits:
        sections[_section_for(commit)].append(commit)

    heading = f"## {version} ({date})" if date else f"## {version}"
    lines = [heading]
    for title, members in sections.items():
        if not members:
            continue
        lines += ["", f"### {title}", ""]
        for commit in sorted(members, key=_sort_key):
            lines += _render_entry(commit, with_type=title == "Other Changes")
    if len(lines) == 1:
        lines += ["", "_No notable changes._"]
    return "\n".join(lines) + "\n"


def _section_for(commit: Commit) -> str:
    if commit.conventional and commit.breaking:
        return "Breaking Changes"
    if commit.conventional and commit.type == "feat":
        return "Features"
    if commit.conventional and commit.type == "fix":
        return "Bug Fixes"
    return "Other Changes"


def _sort_key(commit: Commit) -> tuple[str, str, str, str]:
    return (commit.scope or "", commit.type, commit.subject.lower(), commit.subject)


def _render_entry(commit: Commit, *, with_type: bool) -> list[str]:
    label = commit.scope or ""
    if with_type and commit.conventional:
        label = f"{commit.type}({label})" if label else commit.type
    entry = f"- **{label}:** {commit.subject}" if label else f"- {commit.subject}"
    lines = [entry]
    if commit.breaking_note and commit.breaking_note != commit.subject:
        lines.append(f"  - {commit.breaking_note}")
    return lines


def build_release(base_version: str, messages: Iterable[str], date: str | None = None) -> Release:
    """Parse ``messages`` and return the next :class:`Release` after ``base_version``."""
    commits = [parse_commit(message) for message in messages]
    level = bump_level(commits)
    version = _apply_bump(base_version, level)
    return Release(version=version, bump=level, notes=render_release_notes(version, commits, date))
