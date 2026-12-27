"""Parse Conventional Commits and build SemVer release notes.

Pure standard library.  The module offers three building blocks:

- :func:`parse_commit` turns a commit message into a :class:`Commit`.  The
  header ``type(scope)!: subject`` is parsed per Conventional Commits 1.0.0;
  a ``BREAKING CHANGE:`` (or ``BREAKING-CHANGE:``) footer also marks the
  commit as breaking.  Messages without a conventional header are kept as
  non-conventional commits (``type`` is ``None``) instead of being rejected.
- :func:`next_version` computes the next ``MAJOR.MINOR.PATCH`` version from a
  base version and a commit list.  Breaking changes bump major, ``feat``
  bumps minor and ``fix`` bumps patch.  Before 1.0.0 every bump is shifted
  down one level: breaking changes bump minor and features bump patch.
- :func:`render_release_notes` renders grouped Markdown release notes.

Commit lists may mix raw messages and :class:`Commit` objects.  Entries in
each release-notes section are sorted by scope and subject, so the output
does not depend on the order of the input commits.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "SECTIONS",
    "Commit",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

#: Release-notes section titles, in render order.
SECTIONS = ("Breaking Changes", "Features", "Bug Fixes", "Other Changes")

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<note>.*)$")
_VERSION_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_MAJOR, _MINOR, _PATCH = 3, 2, 1


@dataclass(frozen=True)
class Commit:
    """A parsed commit message.

    ``type`` and ``scope`` are ``None`` when absent; ``type`` is ``None`` for
    non-conventional commits, whose ``subject`` is the first message line.
    ``breaking_note`` holds the ``BREAKING CHANGE`` footer text, if any.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_note: str | None = None

    @property
    def is_conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> Commit:
    """Parse one commit message into a :class:`Commit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(type=None, scope=None, subject=header)

    breaking = match.group("bang") is not None
    breaking_note = None
    for line in lines[1:]:
        footer = _BREAKING_FOOTER_RE.match(line.strip())
        if footer is not None:
            breaking = True
            breaking_note = footer.group("note").strip() or None
            break

    scope = match.group("scope")
    return Commit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=match.group("subject").strip(),
        breaking=breaking,
        breaking_note=breaking_note,
    )


def _coerce(commits: Iterable[str | Commit]) -> list[Commit]:
    return [c if isinstance(c, Commit) else parse_commit(c) for c in commits]


def _bump_level(commit: Commit) -> int:
    if commit.breaking:
        return _MAJOR
    if commit.type == "feat":
        return _MINOR
    if commit.type == "fix":
        return _PATCH
    return 0


def next_version(base: str, commits: Iterable[str | Commit]) -> str:
    """Return the version following ``base`` given ``commits``.

    ``base`` must be a plain ``MAJOR.MINOR.PATCH`` version; anything else
    raises :class:`ValueError`.  ``base`` is returned unchanged when no commit
    warrants a release.
    """
    match = _VERSION_RE.match(base)
    if match is None:
        raise ValueError(f"invalid version {base!r}: expected MAJOR.MINOR.PATCH")
    major, minor, patch = (int(part) for part in match.groups())

    level = max((_bump_level(c) for c in _coerce(commits)), default=0)
    if major == 0 and level > _PATCH:
        level -= 1

    if level == _MAJOR:
        return f"{major + 1}.0.0"
    if level == _MINOR:
        return f"{major}.{minor + 1}.0"
    if level == _PATCH:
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
        text = f"{text}: {commit.breaking_note}"
    elif section == "Other Changes" and commit.type is not None:
        text = f"{commit.type}: {text}"
    if commit.scope:
        text = f"**{commit.scope}:** {text}"
    return f"- {text}"


def _sort_key(commit: Commit) -> tuple[bool, str, str, str]:
    return (commit.scope is not None, commit.scope or "", commit.subject, commit.type or "")


def render_release_notes(version: str, commits: Iterable[str | Commit]) -> str:
    """Render Markdown release notes for ``version`` from ``commits``.

    Sections follow :data:`SECTIONS` order and empty sections are omitted.
    Breaking commits appear only under "Breaking Changes".  Within a section,
    entries are sorted with unscoped entries first, then by scope and subject.
    """
    grouped: dict[str, list[Commit]] = {title: [] for title in SECTIONS}
    for commit in _coerce(commits):
        if commit.subject:
            grouped[_section(commit)].append(commit)

    lines = [f"## {version}"]
    for title in SECTIONS:
        entries = sorted(grouped[title], key=_sort_key)
        if entries:
            lines += ["", f"### {title}", ""]
            lines += [_entry(c, title) for c in entries]
    if len(lines) == 1:
        lines += ["", "_No changes._"]
    return "\n".join(lines) + "\n"
