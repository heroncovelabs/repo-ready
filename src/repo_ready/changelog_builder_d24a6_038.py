"""Build SemVer bumps and Markdown release notes from Conventional Commits.

Pure standard library.

- :func:`parse_commit` turns one commit message into a :class:`ParsedCommit`.
  The header ``type(scope)!: subject`` is parsed per the Conventional Commits
  1.0.0 spec; a ``BREAKING CHANGE:`` (or ``BREAKING-CHANGE:``) footer also
  marks the commit as breaking.  Messages whose header does not match are kept
  as non-conventional commits instead of being rejected.
- :func:`bump_kind` and :func:`next_version` derive the release bump: breaking
  changes bump major, ``feat`` bumps minor and ``fix`` bumps patch.  Before
  1.0.0 (major version ``0``) the public API is unstable, so every bump shifts
  down one level: breaking changes bump minor and ``feat``/``fix`` bump patch.
  Commits of any other kind do not trigger a release.
- :func:`render_release_notes` renders grouped Markdown.  Groups appear in
  :data:`GROUPS` order, empty groups are omitted and entries inside a group
  are sorted by scope then subject, so the output does not depend on the order
  of the input commits.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "GROUPS",
    "MAJOR",
    "MINOR",
    "PATCH",
    "ParsedCommit",
    "bump_kind",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

MAJOR = "major"
MINOR = "minor"
PATCH = "patch"
_BUMP_RANK = {PATCH: 1, MINOR: 2, MAJOR: 3}

#: Release note section titles, in render order.
GROUPS: tuple[str, ...] = ("Breaking Changes", "Features", "Bug Fixes", "Other Changes")

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: (?P<text>\S.*)$")
_FOOTER_RE = re.compile(r"^(?:BREAKING[ -]CHANGE|[A-Za-z0-9-]+)(?:: | #)")
_VERSION_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")


@dataclass(frozen=True)
class ParsedCommit:
    """One parsed commit message.

    ``type`` and ``scope`` are ``None`` for non-conventional commits, whose
    ``subject`` is the first line of the message.  ``breaking_note`` holds the
    text of a ``BREAKING CHANGE`` footer when present.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_note: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> ParsedCommit:
    """Parse a commit message; raise :class:`ValueError` if it is blank."""
    if not isinstance(message, str):
        raise TypeError("commit message must be a string")
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message is empty")

    header = lines[0].strip()
    match = _HEADER_RE.match(header)
    if match is None:
        return ParsedCommit(type=None, scope=None, subject=header)

    note = _breaking_footer(lines[1:])
    scope = match.group("scope")
    return ParsedCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or note is not None,
        breaking_note=note,
    )


def _breaking_footer(lines: list[str]) -> str | None:
    """Return the first ``BREAKING CHANGE`` footer text, with continuation lines."""
    for index, line in enumerate(lines):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("text").strip()]
        for continuation in lines[index + 1 :]:
            if not continuation.strip() or _FOOTER_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(parts)
    return None


def _as_parsed(commits: Iterable[str | ParsedCommit]) -> list[ParsedCommit]:
    return [c if isinstance(c, ParsedCommit) else parse_commit(c) for c in commits]


def bump_kind(commits: Iterable[str | ParsedCommit]) -> str | None:
    """Return the SemVer bump (``major``/``minor``/``patch``) the commits need.

    This is the bump for a stable (>= 1.0.0) version; ``None`` means no commit
    warrants a release.
    """
    kind: str | None = None
    for commit in _as_parsed(commits):
        if commit.breaking:
            candidate: str | None = MAJOR
        elif commit.type == "feat":
            candidate = MINOR
        elif commit.type == "fix":
            candidate = PATCH
        else:
            candidate = None
        if candidate and (kind is None or _BUMP_RANK[candidate] > _BUMP_RANK[kind]):
            kind = candidate
    return kind


def next_version(base: str, commits: Iterable[str | ParsedCommit]) -> str:
    """Return the version following ``base`` (``MAJOR.MINOR.PATCH``).

    Returns ``base`` unchanged when no commit warrants a release.  For 0.x
    versions a breaking change bumps minor and features/fixes bump patch.
    """
    match = _VERSION_RE.match(base.strip()) if isinstance(base, str) else None
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(part) for part in match.groups())

    kind = bump_kind(commits)
    if kind is None:
        return f"{major}.{minor}.{patch}"
    if major == 0:
        kind = MINOR if kind == MAJOR else PATCH

    if kind == MAJOR:
        return f"{major + 1}.0.0"
    if kind == MINOR:
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def _group_of(commit: ParsedCommit) -> str:
    if commit.breaking:
        return "Breaking Changes"
    if commit.type == "feat":
        return "Features"
    if commit.type == "fix":
        return "Bug Fixes"
    return "Other Changes"


def _entry(commit: ParsedCommit, group: str) -> str:
    if not commit.conventional:
        return f"- {commit.subject}"
    if group == "Other Changes":
        scope = f"({commit.scope})" if commit.scope else ""
        return f"- {commit.type}{scope}: {commit.subject}"
    text = commit.subject
    if commit.breaking_note and commit.breaking_note != commit.subject:
        text = f"{commit.subject} ({commit.breaking_note})"
    prefix = f"**{commit.scope}:** " if commit.scope else ""
    return f"- {prefix}{text}"


def render_release_notes(version: str, commits: Iterable[str | ParsedCommit]) -> str:
    """Render Markdown release notes for ``version``, grouped by :data:`GROUPS`.

    Each commit appears exactly once; breaking commits are listed only under
    "Breaking Changes".  The result ends with a single newline.
    """
    grouped: dict[str, list[ParsedCommit]] = {group: [] for group in GROUPS}
    for commit in _as_parsed(commits):
        grouped[_group_of(commit)].append(commit)

    lines = [f"## {version}"]
    for group in GROUPS:
        members = sorted(
            grouped[group],
            key=lambda c: (c.scope or "", c.type or "", c.subject, c.breaking_note or ""),
        )
        if not members:
            continue
        lines += ["", f"### {group}", ""]
        lines += [_entry(commit, group) for commit in members]
    if len(lines) == 1:
        lines += ["", "No notable changes."]
    return "\n".join(lines) + "\n"
