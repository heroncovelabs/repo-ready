"""Parse Conventional Commits and build SemVer release notes from them.

Pure standard library.  :func:`parse_commit` turns one commit message into a
:class:`Commit`; a header of the form ``type(scope)!: subject`` is
conventional, anything else is kept as a non-conventional commit whose
subject is the first line.  A commit is breaking when its header carries
``!`` or its body has a ``BREAKING CHANGE:`` (or ``BREAKING-CHANGE:``)
footer.

:func:`next_version` bumps a ``MAJOR.MINOR.PATCH`` base version by the
largest change in the commit list: breaking changes bump major, ``feat``
bumps minor, ``fix`` and ``perf`` bump patch; other commits do not bump.
Before 1.0.0 every bump shifts down one level (breaking bumps minor,
``feat`` bumps patch), since ``0.y.z`` treats minor as the breaking slot.

:func:`render_release_notes` renders Markdown grouped into
:data:`SECTIONS` order.  Entries within a section are sorted by scope then
subject, so the same commits always render the same notes regardless of
input order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "MAJOR",
    "MINOR",
    "PATCH",
    "SECTIONS",
    "Commit",
    "bump_level",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

#: Bump levels, from smallest to largest.
PATCH = "patch"
MINOR = "minor"
MAJOR = "major"
_LEVEL_RANK = {PATCH: 1, MINOR: 2, MAJOR: 3}

#: Release-note section titles, in render order.
SECTIONS: tuple[str, ...] = ("Breaking Changes", "Features", "Bug Fixes", "Other Changes")

_HEADER = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<note>.*)$")
_FOOTER_TOKEN = re.compile(r"^(?:BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?:: | #)")
_VERSION = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")
_PATCH_TYPES = frozenset({"fix", "perf"})


@dataclass(frozen=True)
class Commit:
    """One parsed commit message.

    ``type`` and ``scope`` are ``None`` for non-conventional commits, whose
    ``subject`` is the message's first line.  ``breaking_note`` holds the
    ``BREAKING CHANGE`` footer text, or ``None`` when there is no footer.
    """

    subject: str
    type: str | None = None
    scope: str | None = None
    breaking: bool = False
    breaking_note: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> Commit:
    """Parse a commit ``message`` into a :class:`Commit`."""
    if not isinstance(message, str):
        raise TypeError("commit message must be a string")
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message is empty")
    header = lines[0].strip()
    match = _HEADER.match(header)
    if match is None:
        return Commit(subject=header)
    note = _breaking_note(lines[1:])
    scope = match.group("scope")
    return Commit(
        subject=match.group("subject").strip(),
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        breaking=bool(match.group("bang")) or note is not None,
        breaking_note=note,
    )


def _breaking_note(body: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text in ``body``, if any.

    The note runs from the footer line through its continuation lines, up to
    a blank line or the next footer token.
    """
    for index, line in enumerate(body):
        match = _BREAKING_FOOTER.match(line)
        if match is None:
            continue
        parts = [match.group("note").strip()]
        for follow in body[index + 1 :]:
            if not follow.strip() or _FOOTER_TOKEN.match(follow):
                break
            parts.append(follow.strip())
        return " ".join(part for part in parts if part)
    return None


def _as_commit(commit: Commit | str) -> Commit:
    return commit if isinstance(commit, Commit) else parse_commit(commit)


def bump_level(commits: Iterable[Commit | str]) -> str | None:
    """Return the largest bump level the commits call for, or ``None``."""
    best: str | None = None
    for commit in map(_as_commit, commits):
        if commit.breaking:
            level: str | None = MAJOR
        elif commit.type == "feat":
            level = MINOR
        elif commit.type in _PATCH_TYPES:
            level = PATCH
        else:
            level = None
        if level is not None and (best is None or _LEVEL_RANK[level] > _LEVEL_RANK[best]):
            best = level
    return best


def next_version(base: str, commits: Iterable[Commit | str]) -> str:
    """Return the version after ``base`` given ``commits``.

    ``base`` must be a plain ``MAJOR.MINOR.PATCH`` version.  It is returned
    unchanged when no commit calls for a bump.
    """
    match = _VERSION.match(base) if isinstance(base, str) else None
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(part) for part in match.groups())
    level = bump_level(commits)
    if major == 0 and level is not None:
        level = MINOR if level == MAJOR else PATCH
    if level == MAJOR:
        return f"{major + 1}.0.0"
    if level == MINOR:
        return f"{major}.{minor + 1}.0"
    if level == PATCH:
        return f"{major}.{minor}.{patch + 1}"
    return base


def _section(commit: Commit) -> str:
    if commit.breaking:
        return "Breaking Changes"
    if commit.type == "feat":
        return "Features"
    if commit.type == "fix":
        return "Bug Fixes"
    return "Other Changes"


def _entry(commit: Commit, section: str) -> str:
    text = commit.subject
    if section == "Breaking Changes" and commit.breaking_note:
        text = f"{commit.subject} ({commit.breaking_note})"
    elif section == "Other Changes" and commit.conventional:
        text = f"{commit.type}: {commit.subject}"
    prefix = f"**{commit.scope}:** " if commit.scope else ""
    return f"- {prefix}{text}"


def _sort_key(commit: Commit) -> tuple[str, str, str, str]:
    return (commit.scope or "", commit.subject, commit.type or "", commit.breaking_note or "")


def render_release_notes(version: str, commits: Iterable[Commit | str]) -> str:
    """Render Markdown release notes for ``version`` from ``commits``.

    Each commit appears once, in the first matching section; empty sections
    are omitted.
    """
    grouped: dict[str, list[Commit]] = {section: [] for section in SECTIONS}
    for commit in map(_as_commit, commits):
        grouped[_section(commit)].append(commit)
    lines = [f"## {version}", ""]
    for section in SECTIONS:
        entries = sorted(grouped[section], key=_sort_key)
        if not entries:
            continue
        lines.append(f"### {section}")
        lines.append("")
        lines.extend(_entry(commit, section) for commit in entries)
        lines.append("")
    if len(lines) == 2:
        lines.extend(["No changes.", ""])
    return "\n".join(lines)
