"""Conventional Commits parser, SemVer next-version and release-notes builder.

Pure standard library.

- :func:`parse_commit` turns one commit message into a :class:`Commit`.  The
  header ``type(scope)!: subject`` is recognised per Conventional Commits
  1.0.0; a ``BREAKING CHANGE:`` (or ``BREAKING-CHANGE:``) footer also marks the
  commit as breaking.  Messages without a conventional header are kept as
  non-conventional commits whose subject is the first line.
- :func:`bump_level` and :func:`next_version` derive the SemVer bump from a
  commit list.  From ``1.0.0`` on, breaking changes bump major, features bump
  minor and fixes bump patch.  Before ``1.0.0`` the public API is unstable, so
  breaking changes bump minor and features and fixes bump patch.  Other commits
  never bump the version.
- :func:`render_release_notes` renders Markdown grouped into
  :data:`SECTIONS`.  Entries are sorted within each section, so the output
  depends only on the set of commits, not on their order.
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

MAJOR = "major"
MINOR = "minor"
PATCH = "patch"

#: Release-notes section titles, in render order.
BREAKING_SECTION = "Breaking Changes"
FEATURES_SECTION = "Features"
FIXES_SECTION = "Fixes"
OTHER_SECTION = "Other Changes"
SECTIONS: tuple[str, ...] = (BREAKING_SECTION, FEATURES_SECTION, FIXES_SECTION, OTHER_SECTION)

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][\w-]*)(?:\((?P<scope>[^()\r\n]+)\))?(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<note>.*)$")
_FOOTER_RE = re.compile(r"^(?:[\w-]+|BREAKING CHANGE)(?:: | #)")
_VERSION_RE = re.compile(r"^v?(?P<major>\d+)\.(?P<minor>\d+)\.(?P<patch>\d+)$")


@dataclass(frozen=True)
class Commit:
    """One parsed commit message.

    ``type`` is lower-cased and ``None`` for non-conventional messages.
    ``breaking_note`` holds the ``BREAKING CHANGE`` footer text, if any.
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
    """Parse ``message`` into a :class:`Commit`."""
    if not isinstance(message, str):
        raise TypeError("commit message must be a string")
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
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
    """Return the ``BREAKING CHANGE`` footer text, joining continuation lines."""
    for index, line in enumerate(body):
        found = _BREAKING_FOOTER_RE.match(line)
        if found is None:
            continue
        parts = [found.group("note").strip()]
        for follow in body[index + 1 :]:
            if not follow.strip() or _FOOTER_RE.match(follow):
                break
            parts.append(follow.strip())
        return " ".join(part for part in parts if part)
    return None


def _parse_all(commits: Iterable[str | Commit]) -> list[Commit]:
    return [commit if isinstance(commit, Commit) else parse_commit(commit) for commit in commits]


def _parse_version(version: str) -> tuple[int, int, int]:
    match = _VERSION_RE.match(version.strip()) if isinstance(version, str) else None
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    return int(match.group("major")), int(match.group("minor")), int(match.group("patch"))


def bump_level(commits: Iterable[str | Commit]) -> str | None:
    """Return the SemVer bump implied by ``commits`` (ignoring 0.x rules)."""
    parsed = _parse_all(commits)
    if any(commit.breaking for commit in parsed):
        return MAJOR
    if any(commit.type == "feat" for commit in parsed):
        return MINOR
    if any(commit.type == "fix" for commit in parsed):
        return PATCH
    return None


def next_version(base: str, commits: Iterable[str | Commit]) -> str:
    """Return the version following ``base`` after releasing ``commits``.

    ``base`` is ``MAJOR.MINOR.PATCH`` with an optional ``v`` prefix; the result
    has no prefix.  Without feature, fix or breaking commits it equals ``base``.
    """
    major, minor, patch = _parse_version(base)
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
        return BREAKING_SECTION
    if commit.type == "feat":
        return FEATURES_SECTION
    if commit.type == "fix":
        return FIXES_SECTION
    return OTHER_SECTION


def _label(commit: Commit, section: str) -> str:
    if section in (FEATURES_SECTION, FIXES_SECTION):
        return commit.scope or ""
    if commit.type is None:
        return ""
    return f"{commit.type}({commit.scope})" if commit.scope else commit.type


def _entry(commit: Commit, section: str) -> str:
    label = _label(commit, section)
    line = f"- **{label}:** {commit.subject}" if label else f"- {commit.subject}"
    if commit.breaking_note and commit.breaking_note != commit.subject:
        line += f"\n  - {commit.breaking_note}"
    return line


def render_release_notes(version: str, commits: Iterable[str | Commit], date: str | None = None) -> str:
    """Render Markdown release notes for ``version`` grouped by :data:`SECTIONS`.

    Empty sections are omitted; ``date`` is appended to the heading if given.
    """
    grouped: dict[str, list[str]] = {section: [] for section in SECTIONS}
    for commit in _parse_all(commits):
        section = _section(commit)
        grouped[section].append(_entry(commit, section))

    heading = f"## {version} ({date})" if date else f"## {version}"
    blocks = [heading]
    for section in SECTIONS:
        if grouped[section]:
            blocks.append(f"### {section}\n\n" + "\n".join(sorted(grouped[section])))
    if len(blocks) == 1:
        blocks.append("_No changes._")
    return "\n\n".join(blocks) + "\n"
