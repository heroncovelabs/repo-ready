"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` turns a raw commit message into a :class:`Commit`, following
the `Conventional Commits <https://www.conventionalcommits.org/>`_ header
grammar ``type(scope)!: subject``.  A commit is breaking when its header has
``!`` or its body carries a ``BREAKING CHANGE:`` (or ``BREAKING-CHANGE:``)
footer.  Messages that do not match the grammar are kept as non-conventional
commits so they still show up in release notes.

``next_version`` computes the next ``MAJOR.MINOR.PATCH`` version:

- from ``1.0.0`` on: breaking -> major, ``feat`` -> minor, ``fix`` -> patch;
- before ``1.0.0`` (``0.y.z``) the public API is unstable, so breaking
  changes bump the minor version and features and fixes bump the patch;
- commits with no release impact (``docs``, ``chore``, non-conventional...)
  leave the version unchanged.

``render_release_notes`` produces grouped Markdown with sections ordered
breaking changes, features, bug fixes, other changes.  Entries are sorted by
scope and subject, so the output does not depend on the commit order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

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
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING CHANGE|[A-Za-z][A-Za-z0-9-]*)(?:: | #)(?P<value>.*)$"
)
_BREAKING_TOKENS = frozenset({"BREAKING CHANGE", "BREAKING-CHANGE"})
_VERSION_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_MAJOR, _MINOR, _PATCH = 3, 2, 1


@dataclass(frozen=True)
class Commit:
    """A parsed commit message.

    ``type`` and ``scope`` are ``None`` for non-conventional commits, whose
    ``subject`` is the first line of the message.  ``breaking_note`` holds the
    text of the ``BREAKING CHANGE`` footer, if any.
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
    """Parse a commit message; raise ``ValueError`` if it is blank."""
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message is empty")
    header = lines[0].strip()
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(subject=header)

    breaking_note = _breaking_footer(lines[1:])
    scope = match.group("scope")
    return Commit(
        subject=match.group("subject").strip(),
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        breaking=bool(match.group("bang")) or breaking_note is not None,
        breaking_note=breaking_note,
    )


def _breaking_footer(body_lines: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer value, joined into one line.

    A footer value continues over following lines until the next footer
    token or the end of the message.
    """
    note: list[str] | None = None
    for line in body_lines:
        footer = _FOOTER_RE.match(line)
        if footer is not None:
            if note is not None:
                break
            if footer.group("token") in _BREAKING_TOKENS:
                note = [footer.group("value").strip()]
        elif note is not None:
            note.append(line.strip())
    if note is None:
        return None
    return " ".join(part for part in note if part)


def _impact(commit: Commit) -> int:
    if commit.breaking:
        return _MAJOR
    if commit.type == "feat":
        return _MINOR
    if commit.type == "fix":
        return _PATCH
    return 0


def next_version(base_version: str, commits: Iterable[Commit]) -> str:
    """Return the next version after ``base_version`` for ``commits``.

    ``base_version`` is ``MAJOR.MINOR.PATCH`` with an optional ``v`` prefix,
    which is not kept in the result.
    """
    match = _VERSION_RE.match(base_version.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base_version!r}")
    major, minor, patch = (int(part) for part in match.groups())

    impact = max((_impact(commit) for commit in commits), default=0)
    if major == 0 and impact:
        # Pre-1.0: breaking changes bump the minor, everything else the patch.
        impact = _MINOR if impact == _MAJOR else _PATCH

    if impact == _MAJOR:
        return f"{major + 1}.0.0"
    if impact == _MINOR:
        return f"{major}.{minor + 1}.0"
    if impact == _PATCH:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _entry(commit: Commit, *, with_type: bool = False) -> str:
    text = f"**{commit.scope}:** {commit.subject}" if commit.scope else commit.subject
    if with_type and commit.type is not None:
        text = f"{commit.type}: {text}"
    return f"- {text}"


def _sort_key(commit: Commit) -> tuple[str, str, str]:
    return (commit.scope or "", commit.subject, commit.type or "")


def render_release_notes(version: str, commits: Iterable[Commit]) -> str:
    """Render grouped Markdown release notes for ``version``."""
    breaking: list[str] = []
    features: list[str] = []
    fixes: list[str] = []
    other: list[str] = []
    for commit in sorted(commits, key=_sort_key):
        if commit.breaking:
            entry = _entry(commit)
            if commit.breaking_note and commit.breaking_note != commit.subject:
                entry += f" — {commit.breaking_note}"
            breaking.append(entry)
        elif commit.type == "feat":
            features.append(_entry(commit))
        elif commit.type == "fix":
            fixes.append(_entry(commit))
        else:
            other.append(_entry(commit, with_type=True))

    sections = [
        ("BREAKING CHANGES", breaking),
        ("Features", features),
        ("Bug Fixes", fixes),
        ("Other Changes", other),
    ]
    parts = [f"## {version}"]
    for title, entries in sections:
        if entries:
            parts.append(f"### {title}\n\n" + "\n".join(entries))
    if len(parts) == 1:
        parts.append("_No changes._")
    return "\n\n".join(parts) + "\n"


def build_release(base_version: str, messages: Iterable[str]) -> tuple[str, str]:
    """Parse ``messages`` and return ``(next_version, release_notes)``."""
    commits = [parse_commit(message) for message in messages]
    version = next_version(base_version, commits)
    return version, render_release_notes(version, commits)
