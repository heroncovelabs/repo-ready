"""Parse Conventional Commits and build the next SemVer release notes.

Pure standard library.

- :func:`parse_commit` turns one commit message into a :class:`ConventionalCommit`
  (type, optional scope, ``!`` marker, ``BREAKING CHANGE`` footer, subject), or
  returns ``None`` when the header does not follow the Conventional Commits
  format.
- :func:`next_version` computes the next ``MAJOR.MINOR.PATCH`` version from a
  base version and a list of commit messages.
- :func:`render_release_notes` renders grouped Markdown release notes.
- :func:`build_release` combines both into a :class:`Release`.

Bump rules: a breaking change bumps major, ``feat`` bumps minor, ``fix`` and
``perf`` bump patch; any other commit (including non-conventional ones) does not
bump.  Before 1.0.0 (major version ``0``) every bump moves down one level:
breaking changes bump minor and features bump patch.

Release notes list sections in :data:`SECTIONS` order and omit empty ones.
Entries within a section are sorted by scope, then text, so the same commits
always render identically regardless of input order.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

__all__ = [
    "BUMP_MAJOR",
    "BUMP_MINOR",
    "BUMP_NONE",
    "BUMP_PATCH",
    "SECTIONS",
    "ConventionalCommit",
    "Release",
    "build_release",
    "bump_level",
    "next_version",
    "parse_commit",
    "parse_version",
    "render_release_notes",
]

BUMP_NONE = "none"
BUMP_PATCH = "patch"
BUMP_MINOR = "minor"
BUMP_MAJOR = "major"
_BUMP_ORDER = (BUMP_NONE, BUMP_PATCH, BUMP_MINOR, BUMP_MAJOR)

#: Release note section headings, in render order.
SECTION_BREAKING = "Breaking Changes"
SECTION_FEATURES = "Features"
SECTION_FIXES = "Bug Fixes"
SECTION_OTHER = "Other Changes"
SECTIONS: tuple[str, ...] = (SECTION_BREAKING, SECTION_FEATURES, SECTION_FIXES, SECTION_OTHER)

_PATCH_TYPES = frozenset({"fix", "perf"})

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<bang>!)?"
    r": (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<text>.*)$")
_VERSION_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")


@dataclass(frozen=True)
class ConventionalCommit:
    """One parsed Conventional Commit message."""

    type: str
    scope: str | None
    subject: str
    breaking: bool
    breaking_note: str | None = None


@dataclass(frozen=True)
class Release:
    """The outcome of :func:`build_release`."""

    previous_version: str
    version: str
    bump: str
    notes: str


def _require_str(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    return value


def _parse_breaking_footer(lines: Sequence[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, joining continuation lines."""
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


def parse_commit(message: str) -> ConventionalCommit | None:
    """Parse ``message``; return ``None`` if its header is not conventional."""
    lines = _require_str(message, "message").strip().splitlines()
    if not lines:
        return None
    match = _HEADER_RE.match(lines[0].strip())
    if match is None:
        return None
    scope = match.group("scope")
    breaking_note = _parse_breaking_footer(lines[1:])
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or breaking_note is not None,
        breaking_note=breaking_note or None,
    )


def parse_version(version: str) -> tuple[int, int, int]:
    """Parse ``MAJOR.MINOR.PATCH`` (optionally prefixed with ``v``)."""
    match = _VERSION_RE.match(_require_str(version, "version").strip())
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    major, minor, patch = (int(part) for part in match.groups())
    return major, minor, patch


def _commit_bump(commit: ConventionalCommit | None) -> str:
    if commit is None:
        return BUMP_NONE
    if commit.breaking:
        return BUMP_MAJOR
    if commit.type == "feat":
        return BUMP_MINOR
    if commit.type in _PATCH_TYPES:
        return BUMP_PATCH
    return BUMP_NONE


def bump_level(messages: Sequence[str]) -> str:
    """Return the highest bump required by ``messages``, ignoring 0.x rules."""
    levels = [_BUMP_ORDER.index(_commit_bump(parse_commit(message))) for message in messages]
    return _BUMP_ORDER[max(levels, default=0)]


def _effective_bump(major: int, messages: Sequence[str]) -> str:
    level = bump_level(messages)
    if major == 0 and level in (BUMP_MAJOR, BUMP_MINOR):
        return _BUMP_ORDER[_BUMP_ORDER.index(level) - 1]
    return level


def _apply_bump(version: tuple[int, int, int], bump: str) -> str:
    major, minor, patch = version
    if bump == BUMP_MAJOR:
        major, minor, patch = major + 1, 0, 0
    elif bump == BUMP_MINOR:
        minor, patch = minor + 1, 0
    elif bump == BUMP_PATCH:
        patch += 1
    return f"{major}.{minor}.{patch}"


def next_version(base_version: str, messages: Sequence[str]) -> str:
    """Return the version that follows ``base_version`` given ``messages``."""
    version = parse_version(base_version)
    return _apply_bump(version, _effective_bump(version[0], messages))


def _entry(commit: ConventionalCommit | None, message: str) -> tuple[str, str, str]:
    """Return ``(section, scope, text)`` for one commit message."""
    if commit is None:
        lines = message.strip().splitlines()
        return SECTION_OTHER, "", lines[0].strip() if lines else ""
    scope = commit.scope or ""
    if commit.breaking:
        return SECTION_BREAKING, scope, commit.breaking_note or commit.subject
    if commit.type == "feat":
        return SECTION_FEATURES, scope, commit.subject
    if commit.type == "fix":
        return SECTION_FIXES, scope, commit.subject
    return SECTION_OTHER, scope, f"{commit.type}: {commit.subject}"


def render_release_notes(version: str, messages: Sequence[str]) -> str:
    """Render grouped Markdown release notes for ``version``."""
    grouped: dict[str, list[tuple[str, str]]] = {section: [] for section in SECTIONS}
    for message in messages:
        section, scope, text = _entry(parse_commit(message), message)
        if text:
            grouped[section].append((scope, text))

    lines = [f"## {_require_str(version, 'version')}"]
    for section in SECTIONS:
        entries = sorted(grouped[section])
        if not entries:
            continue
        lines += ["", f"### {section}", ""]
        lines += [f"- **{scope}:** {text}" if scope else f"- {text}" for scope, text in entries]
    if len(lines) == 1:
        lines += ["", "_No changes._"]
    return "\n".join(lines) + "\n"


def build_release(base_version: str, messages: Sequence[str]) -> Release:
    """Compute the next version for ``messages`` and render its release notes."""
    version = parse_version(base_version)
    bump = _effective_bump(version[0], messages)
    new_version = _apply_bump(version, bump)
    return Release(
        previous_version="{}.{}.{}".format(*version),
        version=new_version,
        bump=bump,
        notes=render_release_notes(new_version, messages),
    )
