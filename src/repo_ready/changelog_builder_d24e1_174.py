"""Conventional Commits parser and deterministic SemVer changelog builder.

``parse_commit`` splits a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ specification into its type,
optional scope, subject and breaking-change markers (a ``!`` before the colon
or a ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footer).  Messages whose
header does not follow the convention are kept as non-conventional commits so
they still appear in the release notes.

``next_version`` derives the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits:

- a breaking change bumps MAJOR, a ``feat`` bumps MINOR, a ``fix`` or
  ``perf`` bumps PATCH, and anything else leaves the version unchanged;
- before 1.0.0 (``0.y.z``) the public API is not considered stable, so a
  breaking change bumps MINOR instead of MAJOR.

``render_release_notes`` produces Markdown grouped into Breaking Changes,
Features, Bug Fixes and Other Changes, in that order.  Entries within a
section are sorted by scope and subject, so the output does not depend on
the order in which commits are supplied.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "ConventionalCommit",
    "bump_level",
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
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_PATCH_TYPES = frozenset({"fix", "perf"})
_BUMP_RANK = {None: 0, "patch": 1, "minor": 2, "major": 3}
_SECTION_TITLES = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` is ``None`` for messages that do not follow the convention; in
    that case ``subject`` holds the first line of the message.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_description: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None

    @property
    def header(self) -> str:
        """The normalized header line, e.g. ``feat(api)!: add endpoint``."""
        if self.type is None:
            return self.subject
        scope = f"({self.scope})" if self.scope else ""
        bang = "!" if self.breaking else ""
        return f"{self.type}{scope}{bang}: {self.subject}"


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a full commit message (header, optional body and footers)."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(type=None, scope=None, subject=header)

    description = _breaking_footer(lines[1:])
    scope = match.group("scope")
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or description is not None,
        breaking_description=description or None,
    )


def _breaking_footer(lines: list[str]) -> str | None:
    """Return the BREAKING CHANGE footer text, or ``None`` if absent.

    The footer value continues over following non-blank lines.  An empty
    string is returned for a footer token without any text.
    """
    for index, line in enumerate(lines):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("text").strip()]
        for continuation in lines[index + 1 :]:
            if not continuation.strip():
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def bump_level(commits: Iterable[ConventionalCommit]) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for *commits*.

    This is the SemVer level ignoring the pre-1.0 adjustment applied by
    :func:`next_version`.
    """
    level: str | None = None
    for commit in commits:
        if commit.breaking:
            candidate = "major"
        elif commit.type == "feat":
            candidate = "minor"
        elif commit.type in _PATCH_TYPES:
            candidate = "patch"
        else:
            candidate = None
        if _BUMP_RANK[candidate] > _BUMP_RANK[level]:
            level = candidate
    return level


def next_version(base: str, commits: Iterable[ConventionalCommit]) -> str:
    """Return the version following *base* (``X.Y.Z``, optional ``v``)."""
    match = _VERSION_RE.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(match.group(k)) for k in ("major", "minor", "patch"))

    level = bump_level(commits)
    if level == "major" and major == 0:
        level = "minor"

    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def render_release_notes(version: str, commits: Iterable[ConventionalCommit]) -> str:
    """Render grouped Markdown release notes for *version*."""
    sections: dict[str, list[tuple[tuple[str, str], list[str]]]] = {
        key: [] for key, _ in _SECTION_TITLES
    }
    for commit in commits:
        section = _section_for(commit)
        sections[section].append(_entry(commit, section))

    lines = [f"## {version}", ""]
    if not any(sections.values()):
        lines += ["No changes.", ""]
    for key, title in _SECTION_TITLES:
        entries = sorted(sections[key])
        if not entries:
            continue
        lines += [f"### {title}", ""]
        for _, entry_lines in entries:
            lines += entry_lines
        lines.append("")
    return "\n".join(lines)


def _section_for(commit: ConventionalCommit) -> str:
    if commit.breaking:
        return "breaking"
    if commit.type in ("feat", "fix"):
        return commit.type
    return "other"


def _entry(
    commit: ConventionalCommit, section: str
) -> tuple[tuple[str, str], list[str]]:
    """Return a sort key and the Markdown lines for one commit."""
    if section == "other":
        return (("", commit.header), [f"- {commit.header}"])
    scope = f"**{commit.scope}:** " if commit.scope else ""
    lines = [f"- {scope}{commit.subject}"]
    if commit.breaking_description:
        lines.append(f"  - {commit.breaking_description}")
    return ((commit.scope or "", commit.subject), lines)
