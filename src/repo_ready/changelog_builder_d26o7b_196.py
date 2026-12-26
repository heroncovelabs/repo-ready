"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` splits a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ specification into its type,
optional scope, breaking marker and subject.  A commit is breaking when its
header carries ``!`` before the colon or when a ``BREAKING CHANGE:`` (or
``BREAKING-CHANGE:``) footer appears after the header.  Messages that do not
follow the convention are still returned, flagged as non-conventional.

``next_version`` computes the next ``MAJOR.MINOR.PATCH`` from a base version:

- ``>= 1.0.0``: breaking -> major, ``feat`` -> minor, ``fix`` -> patch;
- ``0.y.z`` (pre-1.0, public API not yet stable): breaking -> minor,
  ``feat`` -> minor, ``fix`` -> patch, so nothing reaches ``1.0.0``
  implicitly;
- other types and non-conventional commits cause no bump; if no commit is
  releasable the base version is returned unchanged.

``render_release_notes`` produces Markdown grouped as Breaking Changes,
Features, Bug Fixes and Other Changes (empty groups are omitted).  Entries
are sorted by scope then subject, so the output does not depend on the order
commits are supplied in.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "ConventionalCommit",
    "build_release",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?: (?P<subject>.*\S)\s*$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<note>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?:: | #)")
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_GROUPS = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    For non-conventional messages ``type`` is ``None`` and ``subject`` holds
    the first line of the message.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_note: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> ConventionalCommit:
    """Parse one commit message into a :class:`ConventionalCommit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(type=None, scope=None, subject=header)

    note = _breaking_footer_note(lines[1:])
    scope = (match.group("scope") or "").strip()
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope or None,
        subject=match.group("subject"),
        breaking=match.group("bang") is not None or note is not None,
        breaking_note=note or None,
    )


def _breaking_footer_note(body_lines: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, or ``None`` if absent.

    The note may continue over following lines until a blank line or the
    next footer token.
    """
    for index, line in enumerate(body_lines):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("note").strip()]
        for continuation in body_lines[index + 1 :]:
            if not continuation.strip() or _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def _coerce(commits: Iterable[str | ConventionalCommit]) -> list[ConventionalCommit]:
    return [c if isinstance(c, ConventionalCommit) else parse_commit(c) for c in commits]


def _bump_kind(commits: list[ConventionalCommit]) -> str | None:
    if any(c.breaking for c in commits):
        return "major"
    if any(c.type == "feat" for c in commits):
        return "minor"
    if any(c.type == "fix" for c in commits):
        return "patch"
    return None


def next_version(base: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Return the next version after ``base`` for the given commits.

    ``base`` must be ``MAJOR.MINOR.PATCH`` (a leading ``v`` is accepted and
    dropped); a :class:`ValueError` is raised otherwise.
    """
    match = _VERSION_RE.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(match.group(k)) for k in ("major", "minor", "patch"))

    bump = _bump_kind(_coerce(commits))
    if bump == "major" and major == 0:
        bump = "minor"
    if bump == "major":
        return f"{major + 1}.0.0"
    if bump == "minor":
        return f"{major}.{minor + 1}.0"
    if bump == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _group_of(commit: ConventionalCommit) -> str:
    if commit.breaking:
        return "breaking"
    if commit.type in ("feat", "fix"):
        return commit.type
    return "other"


def _entry(commit: ConventionalCommit, group: str) -> str:
    if group == "other" and commit.conventional:
        scope = f"({commit.scope})" if commit.scope else ""
        return f"- {commit.type}{scope}: {commit.subject}"
    prefix = f"**{commit.scope}:** " if commit.scope else ""
    text = f"- {prefix}{commit.subject}"
    if group == "breaking" and commit.breaking_note:
        text += f"\n  - {commit.breaking_note}"
    return text


def _sort_key(commit: ConventionalCommit) -> tuple[str, str, str]:
    return (commit.scope or "", commit.subject, commit.type or "")


def render_release_notes(
    version: str,
    commits: Iterable[str | ConventionalCommit],
    date: str | None = None,
) -> str:
    """Render grouped Markdown release notes for ``version``."""
    grouped: dict[str, list[ConventionalCommit]] = {key: [] for key, _ in _GROUPS}
    for commit in _coerce(commits):
        if commit.subject:
            grouped[_group_of(commit)].append(commit)

    heading = f"## {version} - {date}" if date else f"## {version}"
    sections = [heading]
    for key, title in _GROUPS:
        if grouped[key]:
            entries = [_entry(c, key) for c in sorted(grouped[key], key=_sort_key)]
            sections.append(f"### {title}\n\n" + "\n".join(entries))
    if len(sections) == 1:
        sections.append("_No changes._")
    return "\n\n".join(sections) + "\n"


def build_release(
    base: str,
    messages: Iterable[str | ConventionalCommit],
    date: str | None = None,
) -> dict[str, str]:
    """Compute the next version and its release notes in one step."""
    commits = _coerce(messages)
    version = next_version(base, commits)
    return {"version": version, "notes": render_release_notes(version, commits, date)}
