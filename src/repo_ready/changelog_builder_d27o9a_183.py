"""Build SemVer release notes and next versions from Conventional Commits.

Pure standard library.

- :func:`parse_commit` turns a commit message into a :class:`Commit`.  The
  header ``type(scope)!: subject`` is parsed per Conventional Commits 1.0;
  a ``BREAKING CHANGE:`` (or ``BREAKING-CHANGE:``) footer also marks the
  commit as breaking.  Messages whose header does not match are kept as
  non-conventional commits (``conventional=False``) and never bump the
  version.
- :func:`bump_level` and :func:`next_version` derive the release bump:
  breaking changes are ``major``, ``feat`` is ``minor``, ``fix`` is
  ``patch`` and anything else leaves the version unchanged.  Before 1.0.0
  every bump is shifted down one level (``major`` -> minor, ``minor`` ->
  patch), as the public API is not yet considered stable.
- :func:`render_release_notes` renders grouped Markdown in a fixed section
  order (breaking changes, features, fixes, other changes); entries within a
  section are sorted by scope then subject, so the output does not depend on
  commit order.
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
    "build_release",
    "bump_level",
    "next_version",
    "parse_commit",
    "parse_version",
    "render_release_notes",
]

MAJOR = "major"
MINOR = "minor"
PATCH = "patch"
_LEVEL_RANK = {PATCH: 1, MINOR: 2, MAJOR: 3}

#: Release note section titles, in render order.
SECTIONS: tuple[str, ...] = ("Breaking Changes", "Features", "Bug Fixes", "Other Changes")

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<note>.*)$")
_FOOTER_RE = re.compile(r"^(?:BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?:: | #)")
_VERSION_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")


@dataclass(frozen=True)
class Commit:
    """A parsed commit message.

    ``type`` is lower-cased and empty for non-conventional commits, whose
    ``subject`` is the first line of the message.  ``breaking_note`` holds the
    ``BREAKING CHANGE`` footer text, or ``""`` when there is none.
    """

    type: str
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_note: str = ""
    conventional: bool = True


def parse_commit(message: str) -> Commit:
    """Parse one commit ``message`` into a :class:`Commit`."""
    if not isinstance(message, str):
        raise TypeError("commit message must be a string")
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(type="", scope=None, subject=header, conventional=False)

    scope = match.group("scope")
    note = _breaking_note(lines[1:])
    return Commit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or note is not None,
        breaking_note=note or "",
    )


def _breaking_note(body: Sequence[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, or ``None`` if absent.

    Continuation lines up to the next footer or blank line are joined with
    single spaces.
    """
    for index, line in enumerate(body):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("note").strip()]
        for follow in body[index + 1 :]:
            if not follow.strip() or _FOOTER_RE.match(follow):
                break
            parts.append(follow.strip())
        return " ".join(part for part in parts if part)
    return None


def _as_commits(commits: Iterable[str | Commit]) -> list[Commit]:
    return [c if isinstance(c, Commit) else parse_commit(c) for c in commits]


def parse_version(version: str) -> tuple[int, int, int]:
    """Parse ``MAJOR.MINOR.PATCH`` (optionally ``v``-prefixed) into integers."""
    match = _VERSION_RE.match(version.strip()) if isinstance(version, str) else None
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    major, minor, patch = (int(part) for part in match.groups())
    return major, minor, patch


def bump_level(commits: Iterable[str | Commit]) -> str | None:
    """Return the highest bump the commits require, or ``None`` for no release."""
    best: str | None = None
    for commit in _as_commits(commits):
        if not commit.conventional:
            continue
        if commit.breaking:
            level = MAJOR
        elif commit.type == "feat":
            level = MINOR
        elif commit.type == "fix":
            level = PATCH
        else:
            continue
        if best is None or _LEVEL_RANK[level] > _LEVEL_RANK[best]:
            best = level
    return best


def next_version(base_version: str, commits: Iterable[str | Commit]) -> str:
    """Return the version following ``base_version`` for ``commits``.

    The base is returned unchanged (without a ``v`` prefix) when no commit
    requires a release.
    """
    major, minor, patch = parse_version(base_version)
    level = bump_level(commits)
    if major == 0 and level is not None:
        level = MINOR if level == MAJOR else PATCH
    if level == MAJOR:
        return f"{major + 1}.0.0"
    if level == MINOR:
        return f"{major}.{minor + 1}.0"
    if level == PATCH:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _section(commit: Commit) -> str:
    if commit.breaking:
        return "Breaking Changes"
    if commit.type == "feat":
        return "Features"
    if commit.type == "fix":
        return "Bug Fixes"
    return "Other Changes"


def _entry(commit: Commit) -> str:
    text = commit.subject
    if commit.breaking_note:
        text = f"{text}: {commit.breaking_note}"
    if commit.scope:
        text = f"**{commit.scope}:** {text}"
    return f"- {text}"


def render_release_notes(
    version: str, commits: Iterable[str | Commit], date: str | None = None
) -> str:
    """Render Markdown release notes for ``version`` grouped by :data:`SECTIONS`.

    Empty sections are omitted; with no commits at all the body reads
    ``_No changes._``.  The result always ends with a newline.
    """
    grouped: dict[str, list[Commit]] = {title: [] for title in SECTIONS}
    for commit in _as_commits(commits):
        grouped[_section(commit)].append(commit)

    heading = f"## {version}" + (f" ({date})" if date else "")
    lines = [heading]
    for title in SECTIONS:
        entries = sorted(grouped[title], key=lambda c: (c.scope or "", c.subject, c.breaking_note))
        if not entries:
            continue
        lines += ["", f"### {title}", ""]
        lines += [_entry(commit) for commit in entries]
    if len(lines) == 1:
        lines += ["", "_No changes._"]
    return "\n".join(lines) + "\n"


def build_release(
    base_version: str, messages: Iterable[str], date: str | None = None
) -> tuple[str, str]:
    """Return ``(next_version, release_notes)`` for raw commit ``messages``."""
    commits = _as_commits(messages)
    version = next_version(base_version, commits)
    return version, render_release_notes(version, commits, date)
