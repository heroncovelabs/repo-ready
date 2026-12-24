"""Conventional Commits parser and deterministic SemVer changelog builder.

``parse_commit`` turns a raw commit message into a :class:`Commit` following
the `Conventional Commits <https://www.conventionalcommits.org/>`_ header
grammar ``type(scope)!: subject``.  A change is breaking when the header
carries ``!`` or the body contains a ``BREAKING CHANGE:`` (or
``BREAKING-CHANGE:``) footer.  Messages that do not match the grammar are
kept as non-conventional commits rather than rejected.

``next_version`` computes the next ``MAJOR.MINOR.PATCH`` version:

- from ``1.0.0`` on, breaking changes bump major, ``feat`` bumps minor and
  ``fix`` bumps patch;
- before ``1.0.0`` (``0.y.z``), breaking changes and ``feat`` bump minor and
  ``fix`` bumps patch, so a pre-1.0 project never leaves ``0.x`` implicitly;
- any other commit type (``docs``, ``chore``, non-conventional, ...) does not
  bump, and the base version is returned unchanged.

``render_release_notes`` renders Markdown grouped as Breaking Changes,
Features, Fixes and Other Changes.  Entries within a group are sorted, so the
output depends only on the set of commits, not their order.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "Commit",
    "build_changelog",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<text>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9-]*: |[A-Za-z][A-Za-z0-9-]* #)")
_VERSION_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")

_SECTIONS = ("Breaking Changes", "Features", "Fixes", "Other Changes")


@dataclass(frozen=True)
class Commit:
    """A parsed commit message.

    ``type`` and ``scope`` are ``None`` for non-conventional commits, whose
    ``subject`` is the first line of the message.  ``breaking_note`` holds
    the ``BREAKING CHANGE`` footer text, if any.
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
    """Parse one commit message; raise ``ValueError`` if it is blank."""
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


def _breaking_footer(body: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, joining continuation lines."""
    for index, line in enumerate(body):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("text").strip()]
        for continuation in body[index + 1 :]:
            if _FOOTER_TOKEN_RE.match(continuation) or _BREAKING_FOOTER_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def next_version(base_version: str, commits: Iterable[Commit]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version after ``base_version``.

    ``base_version`` may carry a leading ``v``; the result never does.
    Pre-release and build metadata are not supported.
    """
    match = _VERSION_RE.match(base_version.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base_version!r}")
    major, minor, patch = (int(match.group(name)) for name in ("major", "minor", "patch"))

    commits = list(commits)
    if any(commit.breaking for commit in commits):
        if major == 0:
            return f"0.{minor + 1}.0"
        return f"{major + 1}.0.0"
    if any(commit.type == "feat" for commit in commits):
        return f"{major}.{minor + 1}.0"
    if any(commit.type == "fix" for commit in commits):
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def render_release_notes(version: str, commits: Iterable[Commit]) -> str:
    """Render grouped Markdown release notes for ``version``.

    Breaking commits are listed only under Breaking Changes.  Empty groups
    are omitted.
    """
    groups: dict[str, list[Commit]] = {section: [] for section in _SECTIONS}
    for commit in commits:
        groups[_section(commit)].append(commit)

    out = [f"## {version}", ""]
    if not any(groups.values()):
        out += ["No notable changes.", ""]
    for section in _SECTIONS:
        entries = sorted(groups[section], key=_sort_key)
        if not entries:
            continue
        out += [f"### {section}", ""]
        for commit in entries:
            out += _entry_lines(commit, with_type=section == "Other Changes")
        out.append("")
    return "\n".join(out)


def build_changelog(base_version: str, messages: Iterable[str]) -> tuple[str, str]:
    """Parse ``messages`` and return ``(next_version, release_notes)``."""
    commits = [parse_commit(message) for message in messages]
    version = next_version(base_version, commits)
    return version, render_release_notes(version, commits)


def _section(commit: Commit) -> str:
    if commit.breaking:
        return "Breaking Changes"
    if commit.type == "feat":
        return "Features"
    if commit.type == "fix":
        return "Fixes"
    return "Other Changes"


def _sort_key(commit: Commit) -> tuple[str, str, str, str]:
    return (commit.type or "", commit.scope or "", commit.subject, commit.breaking_note or "")


def _entry_lines(commit: Commit, *, with_type: bool) -> list[str]:
    if not commit.conventional:
        return [f"- {commit.subject}"]
    if with_type:
        label = f"{commit.type}({commit.scope})" if commit.scope else commit.type
        prefix = f"**{label}:** "
    else:
        prefix = f"**{commit.scope}:** " if commit.scope else ""
    lines = [f"- {prefix}{commit.subject}"]
    if commit.breaking_note:
        lines.append(f"  - {commit.breaking_note}")
    return lines
