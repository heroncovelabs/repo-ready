"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` splits a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ format (``type(scope)!: subject``
plus an optional ``BREAKING CHANGE:`` footer) into a :class:`Commit`.
Messages whose header does not match the format are kept as
non-conventional commits so nothing is silently dropped.

``next_version`` derives the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commit messages:

- a breaking change bumps MAJOR, a ``feat`` bumps MINOR, a ``fix`` bumps
  PATCH; any other commit does not trigger a release on its own;
- while MAJOR is ``0`` the public API is unstable, so every bump shifts down
  one level: a breaking change bumps MINOR and a ``feat`` bumps PATCH.

``render_release_notes`` renders grouped Markdown with sections ordered
Breaking Changes, Features, Bug Fixes, Other Changes.  Entries are sorted
within each section, so the output does not depend on commit order.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "Commit",
    "build_release",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<bang>!)?: +(?P<subject>\S.*?)\s*$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: *(?P<note>.*?)\s*$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9-]*|BREAKING CHANGE)(?:: | #)")
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_MAJOR, _MINOR, _PATCH = 3, 2, 1


@dataclass(frozen=True)
class Commit:
    """A parsed commit message.

    ``type`` is ``None`` for messages that are not Conventional Commits; in
    that case ``subject`` is the first non-blank line of the message.
    ``breaking_note`` holds the ``BREAKING CHANGE:`` footer text, if any.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_note: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> Commit:
    """Parse one commit message into a :class:`Commit`."""
    lines = message.strip().splitlines()
    if not lines:
        return Commit(type=None, scope=None, subject="")
    header = lines[0].strip()
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(type=None, scope=None, subject=header)
    scope = match.group("scope")
    note = _breaking_note(lines[1:])
    return Commit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=match.group("subject"),
        breaking=bool(match.group("bang")) or note is not None,
        breaking_note=note,
    )


def _breaking_note(body: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, including continuation lines."""
    for index, line in enumerate(body):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("note")]
        for continuation in body[index + 1 :]:
            if not continuation.strip() or _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def _bump_level(commit: Commit) -> int:
    if commit.breaking:
        return _MAJOR
    if commit.type == "feat":
        return _MINOR
    if commit.type == "fix":
        return _PATCH
    return 0


def next_version(base_version: str, messages: Iterable[str]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version after ``base_version``.

    ``base_version`` may carry a leading ``v``; the result never does.  If no
    commit warrants a release, the base version is returned unchanged.
    """
    match = _VERSION_RE.match(base_version.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base_version!r}")
    major, minor, patch = (int(match.group(name)) for name in ("major", "minor", "patch"))
    level = max((_bump_level(parse_commit(message)) for message in messages), default=0)
    if major == 0 and level > _PATCH:
        level -= 1
    if level == _MAJOR:
        return f"{major + 1}.0.0"
    if level == _MINOR:
        return f"{major}.{minor + 1}.0"
    if level == _PATCH:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


_SECTION_TITLES = ("Breaking Changes", "Features", "Bug Fixes", "Other Changes")
_OTHER_SECTION = 3


def _section_index(commit: Commit) -> int:
    if commit.breaking:
        return 0
    if commit.type == "feat":
        return 1
    if commit.type == "fix":
        return 2
    return _OTHER_SECTION


def _entry(commit: Commit, label: str | None) -> str:
    prefix = f"**{label}:** " if label else ""
    text = commit.subject
    if commit.breaking_note:
        text = f"{text} — {commit.breaking_note}"
    return f"- {prefix}{text}"


def render_release_notes(version: str, messages: Iterable[str], date: str | None = None) -> str:
    """Render grouped Markdown release notes for ``version``.

    Each commit appears in exactly one section.  Breaking, feature and fix
    entries are labelled by scope; other entries by ``type(scope)`` so the
    kind of change stays visible.
    """
    sections: list[list[tuple[str, str, str]]] = [[] for _ in _SECTION_TITLES]
    for message in messages:
        commit = parse_commit(message)
        if not commit.subject:
            continue
        index = _section_index(commit)
        if index == _OTHER_SECTION and commit.type:
            label = f"{commit.type}({commit.scope})" if commit.scope else commit.type
        else:
            label = commit.scope
        sections[index].append((label or "", commit.subject, _entry(commit, label)))

    heading = f"## {version} ({date})" if date else f"## {version}"
    blocks = [heading]
    for title, entries in zip(_SECTION_TITLES, sections):
        if entries:
            lines = [entry for _, _, entry in sorted(entries)]
            blocks.append(f"### {title}\n\n" + "\n".join(lines))
    if len(blocks) == 1:
        blocks.append("_No changes._")
    return "\n\n".join(blocks) + "\n"


def build_release(
    base_version: str, messages: Iterable[str], date: str | None = None
) -> tuple[str, str]:
    """Return ``(next_version, release_notes)`` for ``messages`` after ``base_version``."""
    commits = list(messages)
    version = next_version(base_version, commits)
    return version, render_release_notes(version, commits, date)
