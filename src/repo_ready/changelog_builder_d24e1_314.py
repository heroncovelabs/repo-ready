"""Conventional Commits parser and deterministic SemVer changelog builder.

``parse_commit`` splits a commit message into the parts defined by the
`Conventional Commits <https://www.conventionalcommits.org/>`_ spec: a
``type``, an optional ``(scope)``, an optional ``!`` breaking marker and the
subject, plus any ``BREAKING CHANGE:`` (or ``BREAKING-CHANGE:``) footer.
Messages whose header does not follow the convention are kept as
non-conventional commits so they still appear in the release notes.

``next_version`` derives the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits:

- a breaking change bumps the major version;
- a ``feat`` bumps the minor version;
- a ``fix`` or ``perf`` bumps the patch version;
- anything else leaves the version unchanged.

Before 1.0.0 (``0.y.z``) the public API is not considered stable, so a
breaking change bumps the minor version instead of producing ``1.0.0``.

``render_release_notes`` produces Markdown grouped into Breaking Changes,
Features, Bug Fixes and Other Changes, in that order.  Entries are sorted
within each group so the output does not depend on the order of the input.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "ConventionalCommit",
    "build_changelog",
    "next_version",
    "parse_commit",
    "release_bump",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<text>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9-]*|BREAKING[ -]CHANGE)(?:: | #)")
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_BUMP_RANK = {None: 0, "patch": 1, "minor": 2, "major": 3}
_PATCH_TYPES = frozenset({"fix", "perf"})
_SECTIONS = ("Breaking Changes", "Features", "Bug Fixes", "Other Changes")


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` is ``None`` (and ``conventional`` is ``False``) when the header
    does not follow the Conventional Commits format; ``subject`` then holds
    the first line of the message.  ``breaking_note`` is the text of the
    ``BREAKING CHANGE`` footer, if any.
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
    """Parse a single commit message."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(type=None, scope=None, subject=header)

    scope = (match.group("scope") or "").strip() or None
    note = _breaking_footer(lines[1:])
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope,
        subject=match.group("subject").strip(),
        breaking=match.group("bang") is not None or note is not None,
        breaking_note=note,
    )


def _breaking_footer(lines: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, joining continuation lines."""
    for index, line in enumerate(lines):
        found = _BREAKING_FOOTER_RE.match(line.rstrip())
        if found is None:
            continue
        parts = [found.group("text").strip()]
        for continuation in lines[index + 1 :]:
            continuation = continuation.strip()
            if not continuation or _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation)
        return " ".join(part for part in parts if part) or None
    return None


def _bump_for(commit: ConventionalCommit) -> str | None:
    if not commit.conventional:
        return None
    if commit.breaking:
        return "major"
    if commit.type == "feat":
        return "minor"
    if commit.type in _PATCH_TYPES:
        return "patch"
    return None


def release_bump(commits: Iterable[ConventionalCommit]) -> str | None:
    """Return the strongest SemVer bump (``major``/``minor``/``patch``) or ``None``."""
    bump: str | None = None
    for commit in commits:
        candidate = _bump_for(commit)
        if _BUMP_RANK[candidate] > _BUMP_RANK[bump]:
            bump = candidate
    return bump


def next_version(base_version: str, commits: Iterable[ConventionalCommit]) -> str:
    """Return the version following ``base_version`` for ``commits``.

    ``base_version`` must be ``MAJOR.MINOR.PATCH`` with an optional leading
    ``v``; the result never carries the prefix.  Pre-1.0 versions turn a
    breaking change into a minor bump.
    """
    match = _VERSION_RE.match(base_version.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base_version!r}")
    major, minor, patch = (int(match.group(part)) for part in ("major", "minor", "patch"))

    bump = release_bump(commits)
    if bump == "major" and major == 0:
        bump = "minor"
    if bump == "major":
        return f"{major + 1}.0.0"
    if bump == "minor":
        return f"{major}.{minor + 1}.0"
    if bump == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _section(commit: ConventionalCommit) -> str:
    if commit.breaking:
        return "Breaking Changes"
    if commit.type == "feat":
        return "Features"
    if commit.type == "fix":
        return "Bug Fixes"
    return "Other Changes"


def _entry(commit: ConventionalCommit, section: str) -> str:
    text = commit.subject
    if section == "Breaking Changes" and commit.breaking_note:
        text = f"{commit.subject} — {commit.breaking_note}"
    if section == "Other Changes" and commit.conventional:
        label = f"{commit.type}({commit.scope})" if commit.scope else commit.type
        return f"- **{label}:** {text}"
    if commit.scope:
        return f"- **{commit.scope}:** {text}"
    return f"- {text}"


def render_release_notes(
    version: str, commits: Iterable[ConventionalCommit], date: str | None = None
) -> str:
    """Render grouped Markdown release notes for ``version``.

    Empty groups are omitted; entries within a group are sorted by scope,
    subject and type so the output is independent of commit order.
    """
    grouped: dict[str, list[ConventionalCommit]] = {name: [] for name in _SECTIONS}
    for commit in commits:
        if commit.subject:
            grouped[_section(commit)].append(commit)

    heading = f"## {version} ({date})" if date else f"## {version}"
    lines = [heading]
    for name in _SECTIONS:
        entries = sorted(
            grouped[name],
            key=lambda c: (c.scope or "", c.subject, c.type or "", c.breaking_note or ""),
        )
        if not entries:
            continue
        lines += ["", f"### {name}", ""]
        lines += [_entry(commit, name) for commit in entries]
    if len(lines) == 1:
        lines += ["", "_No changes._"]
    return "\n".join(lines) + "\n"


def build_changelog(
    base_version: str, messages: Iterable[str], date: str | None = None
) -> tuple[str, str]:
    """Parse ``messages`` and return ``(next_version, release_notes)``."""
    commits = [parse_commit(message) for message in messages]
    version = next_version(base_version, commits)
    return version, render_release_notes(version, commits, date)
