"""Parse Conventional Commits and build the next SemVer version and release notes.

Pure standard library.

- :func:`parse_commit` turns a commit message into a :class:`ConventionalCommit`.
  The header must look like ``type(scope)!: subject`` (scope and ``!`` are
  optional).  A ``BREAKING CHANGE:`` or ``BREAKING-CHANGE:`` footer in the body
  also marks the commit as breaking and its text becomes the breaking note.
  Messages whose header does not match are kept as non-conventional commits
  (``type`` is ``None``) with their first line as the subject.
- :func:`next_version` computes the next ``MAJOR.MINOR.PATCH`` version from a
  base version and a list of commits.  Breaking changes bump major, ``feat``
  bumps minor and ``fix``/``perf`` bump patch; other commits do not bump.
  Before 1.0.0 a breaking change bumps minor instead of major, so ``0.x``
  releases never jump to ``1.0.0`` on their own.
- :func:`render_release_notes` renders grouped Markdown in the fixed section
  order of :data:`SECTIONS`.  Entries are sorted within a section, so the same
  set of commits always yields the same text regardless of input order.
- :func:`build_release` combines the two into a :class:`Release`.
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
    "ConventionalCommit",
    "Release",
    "build_release",
    "bump_level",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

MAJOR = "major"
MINOR = "minor"
PATCH = "patch"

#: Release note section titles, in render order.
SECTIONS: tuple[str, ...] = ("Breaking Changes", "Features", "Bug Fixes", "Other Changes")

_FEATURE_TYPES = frozenset({"feat"})
_FIX_TYPES = frozenset({"fix", "perf"})

_HEADER = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<bang>!)?"
    r": (?P<subject>\S.*)$"
)
_BREAKING_FOOTER = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<note>.*)$")
_FOOTER_TOKEN = re.compile(r"^(?:[A-Za-z][A-Za-z0-9-]*|BREAKING CHANGE)(?:: | #)")
_VERSION = re.compile(r"^v?(?P<major>\d+)\.(?P<minor>\d+)\.(?P<patch>\d+)$")


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit; ``type`` is ``None`` for non-conventional messages."""

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_note: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


@dataclass(frozen=True)
class Release:
    """The outcome of :func:`build_release`.

    ``bump`` is the :func:`bump_level` of the commits (before pre-1.0 rules),
    or ``None`` if nothing bumps.
    """

    version: str
    bump: str | None
    notes: str


def parse_commit(message: str) -> ConventionalCommit:
    """Parse one commit message into a :class:`ConventionalCommit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER.match(header)
    if match is None:
        return ConventionalCommit(type=None, scope=None, subject=header)

    note = _breaking_note(lines[1:])
    scope = match.group("scope")
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or note is not None,
        breaking_note=note or None,
    )


def _breaking_note(body: list[str]) -> str | None:
    """Return the text of the first breaking footer, or ``None`` if absent.

    The note continues over following lines until a blank line or the next
    footer token.
    """
    for index, line in enumerate(body):
        match = _BREAKING_FOOTER.match(line)
        if match is None:
            continue
        parts = [match.group("note").strip()]
        for continuation in body[index + 1 :]:
            if not continuation.strip() or _FOOTER_TOKEN.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def _coerce(commits: Iterable[str | ConventionalCommit]) -> list[ConventionalCommit]:
    return [c if isinstance(c, ConventionalCommit) else parse_commit(c) for c in commits]


def bump_level(commits: Iterable[str | ConventionalCommit]) -> str | None:
    """Return the strongest bump required by ``commits``, ignoring pre-1.0 rules."""
    level = None
    for commit in _coerce(commits):
        if commit.breaking:
            return MAJOR
        if commit.type in _FEATURE_TYPES:
            level = MINOR
        elif commit.type in _FIX_TYPES and level is None:
            level = PATCH
    return level


def next_version(base_version: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Return the version after ``base_version`` implied by ``commits``.

    ``base_version`` is ``MAJOR.MINOR.PATCH`` with an optional ``v`` prefix;
    the result never has the prefix.  Without a bump the base is returned.
    """
    return _next_version(base_version, bump_level(commits))


def _next_version(base_version: str, level: str | None) -> str:
    match = _VERSION.match(base_version.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base_version!r}")
    major, minor, patch = (int(match.group(part)) for part in ("major", "minor", "patch"))

    if level == MAJOR and major == 0:
        level = MINOR
    if level == MAJOR:
        return f"{major + 1}.0.0"
    if level == MINOR:
        return f"{major}.{minor + 1}.0"
    if level == PATCH:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _section(commit: ConventionalCommit) -> str:
    if commit.breaking:
        return "Breaking Changes"
    if commit.type in _FEATURE_TYPES:
        return "Features"
    if commit.type in _FIX_TYPES:
        return "Bug Fixes"
    return "Other Changes"


def _entry(commit: ConventionalCommit) -> str:
    text = commit.subject
    if commit.breaking and commit.breaking_note:
        text = f"{text}: {commit.breaking_note}"
    if commit.scope:
        text = f"**{commit.scope}:** {text}"
    return f"- {text}"


def render_release_notes(version: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Render grouped Markdown release notes for ``version``.

    Each commit appears once, in the first matching section of
    :data:`SECTIONS`; empty sections are omitted.
    """
    grouped: dict[str, list[ConventionalCommit]] = {title: [] for title in SECTIONS}
    for commit in _coerce(commits):
        grouped[_section(commit)].append(commit)

    lines = [f"## {version}"]
    for title in SECTIONS:
        entries = grouped[title]
        if not entries:
            continue
        entries.sort(key=lambda c: (c.scope or "", c.subject, c.breaking_note or ""))
        lines.extend(["", f"### {title}", ""])
        lines.extend(_entry(commit) for commit in entries)
    if len(lines) == 1:
        lines.extend(["", "No changes."])
    return "\n".join(lines) + "\n"


def build_release(base_version: str, commits: Iterable[str | ConventionalCommit]) -> Release:
    """Compute the next version from ``base_version`` and render its notes."""
    parsed = _coerce(commits)
    level = bump_level(parsed)
    version = _next_version(base_version, level)
    return Release(version=version, bump=level, notes=render_release_notes(version, parsed))
