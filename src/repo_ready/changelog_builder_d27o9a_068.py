"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` splits a commit message into the parts defined by the
`Conventional Commits <https://www.conventionalcommits.org/>`_ spec: a
``type``, an optional ``(scope)``, an optional ``!`` breaking marker and the
subject, plus a ``BREAKING CHANGE:`` (or ``BREAKING-CHANGE:``) footer in the
body.  Messages whose header does not follow the convention are kept as
non-conventional commits rather than rejected.

``next_version`` derives the next release from a base version:

- ``>= 1.0.0``: breaking change -> major, ``feat`` -> minor, ``fix`` -> patch;
- ``0.x.y``: the public API is not stable yet, so everything shifts down one
  level: breaking change -> minor, ``feat`` and ``fix`` -> patch.

Other types (``docs``, ``chore``...) and non-conventional commits do not
trigger a release, so the base version is returned unchanged.

``render_release_notes`` produces Markdown grouped as Breaking Changes,
Features, Bug Fixes and Other Changes.  Entries are sorted within each group,
so the output depends only on the set of commits, not on their order.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "Commit",
    "build_release",
    "bump_level",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<note>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?:: | #)")
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_LEVELS = ("patch", "minor", "major")


@dataclass(frozen=True)
class Commit:
    """A parsed commit message.

    ``type`` and ``scope`` are ``None`` for non-conventional commits, whose
    ``subject`` is simply the first line of the message.  ``breaking_note`` is
    the text of the ``BREAKING CHANGE`` footer, if any.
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
    """Parse one commit message into a :class:`Commit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(subject=header)

    note = _breaking_footer(lines[1:])
    return Commit(
        subject=match["subject"].strip(),
        type=match["type"].lower(),
        scope=match["scope"].strip() if match["scope"] else None,
        breaking=bool(match["bang"]) or note is not None,
        breaking_note=note,
    )


def _breaking_footer(body: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, including continuation lines."""
    for index, line in enumerate(body):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match["note"].strip()]
        for continuation in body[index + 1 :]:
            if not continuation.strip() or _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def _parse_version(version: str) -> tuple[int, int, int]:
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(f"invalid base version: {version!r} (expected MAJOR.MINOR.PATCH)")
    return int(match["major"]), int(match["minor"]), int(match["patch"])


def bump_level(commits: Iterable[Commit], *, pre_1_0: bool = False) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for ``commits``.

    With ``pre_1_0`` every level is shifted down one step (major -> minor,
    minor -> patch), following the 0.x convention.
    """
    rank = -1
    for commit in commits:
        if commit.breaking:
            rank = max(rank, 2)
        elif commit.type == "feat":
            rank = max(rank, 1)
        elif commit.type == "fix":
            rank = max(rank, 0)
    if rank < 0:
        return None
    if pre_1_0:
        rank = max(rank - 1, 0)
    return _LEVELS[rank]


def next_version(base_version: str, commits: Iterable[Commit]) -> str:
    """Return the version that follows ``base_version`` given ``commits``."""
    major, minor, patch = _parse_version(base_version)
    level = bump_level(commits, pre_1_0=major == 0)
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _entry(commit: Commit, *, show_type: bool = False) -> str:
    label = commit.scope
    if show_type and commit.type is not None:
        label = f"{commit.type}({commit.scope})" if commit.scope else commit.type
    line = f"- **{label}:** {commit.subject}" if label else f"- {commit.subject}"
    if commit.breaking_note:
        line += f"\n  - {commit.breaking_note}"
    return line


def _sort_key(commit: Commit) -> tuple[str, str, str]:
    return (commit.scope or "", commit.type or "", commit.subject)


def render_release_notes(version: str, commits: Iterable[Commit]) -> str:
    """Render grouped Markdown release notes for ``version``."""
    groups: dict[str, list[Commit]] = {
        "Breaking Changes": [],
        "Features": [],
        "Bug Fixes": [],
        "Other Changes": [],
    }
    for commit in commits:
        if commit.breaking:
            groups["Breaking Changes"].append(commit)
        elif commit.type == "feat":
            groups["Features"].append(commit)
        elif commit.type == "fix":
            groups["Bug Fixes"].append(commit)
        else:
            groups["Other Changes"].append(commit)

    sections = [f"## {version}"]
    for title, members in groups.items():
        if not members:
            continue
        show_type = title in ("Breaking Changes", "Other Changes")
        entries = [_entry(c, show_type=show_type) for c in sorted(members, key=_sort_key)]
        sections.append(f"### {title}\n\n" + "\n".join(entries))
    if len(sections) == 1:
        sections.append("No changes.")
    return "\n\n".join(sections) + "\n"


def build_release(base_version: str, messages: Iterable[str]) -> tuple[str, str]:
    """Parse ``messages`` and return ``(next_version, release_notes)``."""
    commits = [parse_commit(message) for message in messages]
    version = next_version(base_version, commits)
    return version, render_release_notes(version, commits)
