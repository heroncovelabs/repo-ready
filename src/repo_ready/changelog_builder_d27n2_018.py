"""Conventional Commits parser and deterministic SemVer changelog builder.

``parse_commit`` turns a full commit message (header, optional body, and
footers) into a :class:`ParsedCommit`, ``next_version`` derives the next
semantic version from a base version and a list of parsed commits, and
``render_release_notes`` renders grouped Markdown release notes ordered as
Breaking Changes, Features, Fixes, and Other Changes.

Messages that do not follow https://www.conventionalcommits.org/ are kept as
non-conventional commits: they are listed under Other Changes and never bump
the version.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

# ``type(scope)!: subject``
_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()]*)\))?"
    r"(?P<bang>!)?"
    r":[ \t]+(?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE:[ \t]*(?P<note>.*)$")
# Any git-trailer style footer token, used to end a multi-line breaking note.
_FOOTER_TOKEN_RE = re.compile(r"^(?:BREAKING[ -]CHANGE|[A-Za-z0-9-]+)(?::[ \t]| #)")
_SEMVER_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")

FEATURE_TYPES = frozenset({"feat"})
FIX_TYPES = frozenset({"fix", "perf"})

# Display order of the release-note groups.
GROUP_TITLES = ("Breaking Changes", "Features", "Fixes", "Other Changes")


@dataclass(frozen=True)
class ParsedCommit:
    """One parsed commit message.

    ``type`` is lower-cased and is ``None`` for a non-conventional message, in
    which case ``subject`` is its first line.  ``scope`` is ``None`` when
    absent or blank.  ``breaking`` is true for a ``!`` header marker or a
    ``BREAKING CHANGE:`` footer, whose text is kept in ``breaking_note``.
    """

    type: str | None
    subject: str
    scope: str | None = None
    breaking: bool = False
    breaking_note: str | None = None

    @property
    def is_conventional(self) -> bool:
        return self.type is not None

    @property
    def group(self) -> str:
        """Return the release-note group title this commit belongs to."""
        if self.breaking:
            return "Breaking Changes"
        if self.type in FEATURE_TYPES:
            return "Features"
        if self.type in FIX_TYPES:
            return "Fixes"
        return "Other Changes"


def parse_commit(message: str) -> ParsedCommit:
    """Parse a full commit ``message`` into a :class:`ParsedCommit`.

    Raises ``ValueError`` for an empty message.
    """
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message is empty")
    header = lines[0].strip()
    match = _HEADER_RE.match(header)
    if match is None:
        return ParsedCommit(type=None, subject=_one_line(header))

    note = _breaking_footer(lines[1:])
    return ParsedCommit(
        type=match.group("type").lower(),
        subject=_one_line(match.group("subject")),
        scope=_one_line(match.group("scope") or "") or None,
        breaking=match.group("bang") is not None or note is not None,
        breaking_note=note or None,
    )


def parse_commits(messages: Iterable[str]) -> list[ParsedCommit]:
    """Parse each of ``messages`` in input order, skipping empty ones."""
    return [parse_commit(message) for message in messages if message.strip()]


def next_version(base_version: str, commits: Iterable[ParsedCommit]) -> str:
    """Return the ``MAJOR.MINOR.PATCH`` version that follows ``base_version``.

    From 1.0.0 on, a breaking commit bumps major, a feature bumps minor, and a
    fix bumps patch.  Before 1.0.0 the major version stays at 0: breaking
    commits and features bump minor and fixes bump patch.  Other commits do not
    bump, so the base version is returned unchanged when nothing qualifies.
    A leading ``v`` is accepted and dropped.

    Raises ``ValueError`` if ``base_version`` is not a plain semantic version.
    """
    match = _SEMVER_RE.match(base_version.strip())
    if match is None:
        raise ValueError(f"not a semantic version: {base_version!r}")
    major, minor, patch = (int(match.group(part)) for part in ("major", "minor", "patch"))

    groups = {commit.group for commit in commits}
    if "Breaking Changes" in groups:
        return f"0.{minor + 1}.0" if major == 0 else f"{major + 1}.0.0"
    if "Features" in groups:
        return f"{major}.{minor + 1}.0"
    if "Fixes" in groups:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def render_release_notes(version: str, commits: Iterable[ParsedCommit]) -> str:
    """Render Markdown release notes for ``version``.

    Commits are grouped under Breaking Changes, Features, Fixes, and Other
    Changes (in that order, empty groups omitted) and keep their input order
    within a group.  Breaking notes are rendered as a nested bullet.
    """
    grouped: dict[str, list[ParsedCommit]] = {title: [] for title in GROUP_TITLES}
    for commit in commits:
        grouped[commit.group].append(commit)

    lines = [f"## {_one_line(version)}", ""]
    if not any(grouped.values()):
        lines.append("_No notable changes._")
    for title in GROUP_TITLES:
        if not grouped[title]:
            continue
        lines += [f"### {title}", ""]
        for commit in grouped[title]:
            lines += _render_commit(commit)
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def _breaking_footer(body: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, or ``None`` if absent."""
    for index, line in enumerate(body):
        match = _BREAKING_FOOTER_RE.match(line.strip())
        if match is None:
            continue
        parts = [match.group("note")]
        for continuation in body[index + 1 :]:
            if not continuation.strip() or _FOOTER_TOKEN_RE.match(continuation.strip()):
                break
            parts.append(continuation)
        return _one_line(" ".join(parts))
    return None


def _render_commit(commit: ParsedCommit) -> list[str]:
    prefix = f"**{commit.scope}:** " if commit.scope else ""
    lines = [f"- {prefix}{commit.subject}"]
    if commit.breaking_note:
        lines.append(f"  - {commit.breaking_note}")
    return lines


def _one_line(text: str) -> str:
    return " ".join(text.split())
