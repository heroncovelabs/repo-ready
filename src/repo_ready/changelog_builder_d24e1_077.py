"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` reads a single commit message following the
`Conventional Commits <https://www.conventionalcommits.org/>`_ format::

    type(scope)!: subject

    optional body

    BREAKING CHANGE: description of the incompatible change

Messages that do not match the header grammar are not conventional and
``parse_commit`` returns ``None`` for them.

``next_version`` derives the next semantic version from a base version and a
list of commit messages:

- any breaking change bumps MAJOR, a ``feat`` bumps MINOR and a ``fix`` or
  ``perf`` bumps PATCH; other types and non-conventional commits do not bump;
- while the major version is ``0`` (pre-1.0), a breaking change bumps MINOR
  instead of MAJOR, so ``0.x`` releases never jump to ``1.0.0`` on their own;
- when nothing warrants a bump, the base version is returned unchanged.

``render_release_notes`` produces Markdown grouped, in this order, into
breaking changes, features, bug fixes and other changes (other conventional
types plus non-conventional commits).  Entries within a group are sorted by
scope and subject, so the output does not depend on commit order.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "ConventionalCommit",
    "build_release_notes",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*?)\s*$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<value>.*)$")
_FOOTER_RE = re.compile(r"^(?:BREAKING[ -]CHANGE|[A-Za-z0-9-]+)(?:: | #)")
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_PATCH_TYPES = frozenset({"fix", "perf"})

_BREAKING = "Breaking changes"
_FEATURES = "Features"
_FIXES = "Bug fixes"
_OTHER = "Other changes"
_GROUP_ORDER = (_BREAKING, _FEATURES, _FIXES, _OTHER)


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed Conventional Commit message."""

    type: str
    scope: str | None
    subject: str
    breaking: bool
    breaking_note: str | None = None


def parse_commit(message: str) -> ConventionalCommit | None:
    """Parse ``message``; return ``None`` if it is not a Conventional Commit."""
    lines = message.strip().splitlines()
    if not lines:
        return None
    header = _HEADER_RE.match(lines[0])
    if header is None:
        return None
    scope = header.group("scope")
    note = _breaking_note(lines[1:])
    return ConventionalCommit(
        type=header.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=header.group("subject"),
        breaking=bool(header.group("bang")) or note is not None,
        breaking_note=note,
    )


def _breaking_note(lines: list[str]) -> str | None:
    """Return the text of the first ``BREAKING CHANGE`` footer, if any.

    The footer value continues over following lines until the next footer
    token; continuation lines are joined with single spaces.
    """
    for index, line in enumerate(lines):
        footer = _BREAKING_FOOTER_RE.match(line)
        if footer is None:
            continue
        parts = [footer.group("value").strip()]
        for continuation in lines[index + 1 :]:
            if _FOOTER_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def _parse_version(version: str) -> tuple[int, int, int]:
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {version!r}")
    return int(match["major"]), int(match["minor"]), int(match["patch"])


def next_version(base_version: str, messages: Iterable[str]) -> str:
    """Return the version following ``base_version`` for ``messages``.

    ``base_version`` must be ``MAJOR.MINOR.PATCH`` with an optional leading
    ``v``; the result never carries the prefix.
    """
    major, minor, patch = _parse_version(base_version)
    commits = [c for c in map(parse_commit, messages) if c is not None]
    breaking = any(c.breaking for c in commits)
    feature = any(c.type == "feat" for c in commits)
    fix = any(c.type in _PATCH_TYPES for c in commits)

    if breaking and major > 0:
        return f"{major + 1}.0.0"
    if breaking or feature:
        return f"{major}.{minor + 1}.0"
    if fix:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _entry(commit: ConventionalCommit, show_type: bool) -> str:
    text = commit.subject
    if commit.scope:
        text = f"**{commit.scope}:** {text}"
    if show_type:
        text = f"{commit.type}: {text}"
    return text


def render_release_notes(
    version: str, messages: Iterable[str], date: str | None = None
) -> str:
    """Render grouped Markdown release notes for ``messages``.

    Blank messages are skipped.  A breaking commit is listed only under
    breaking changes, followed by its ``BREAKING CHANGE`` note when present.
    """
    groups: dict[str, list[tuple[tuple[str, str], str]]] = {
        name: [] for name in _GROUP_ORDER
    }
    for message in messages:
        commit = parse_commit(message)
        if commit is None:
            stripped = message.strip()
            if stripped:
                first_line = stripped.splitlines()[0].strip()
                groups[_OTHER].append((("", first_line), f"- {first_line}"))
            continue
        key = (commit.scope or "", commit.subject)
        if commit.breaking:
            item = f"- {_entry(commit, show_type=False)}"
            if commit.breaking_note:
                item += f"\n  - {commit.breaking_note}"
            groups[_BREAKING].append((key, item))
        elif commit.type == "feat":
            groups[_FEATURES].append((key, f"- {_entry(commit, show_type=False)}"))
        elif commit.type == "fix":
            groups[_FIXES].append((key, f"- {_entry(commit, show_type=False)}"))
        else:
            groups[_OTHER].append((key, f"- {_entry(commit, show_type=True)}"))

    heading = f"## {version}" if date is None else f"## {version} ({date})"
    sections = [heading]
    for name in _GROUP_ORDER:
        entries = sorted(groups[name])
        if entries:
            sections.append(f"### {name}\n\n" + "\n".join(e for _, e in entries))
    if len(sections) == 1:
        sections.append("_No notable changes._")
    return "\n\n".join(sections) + "\n"


def build_release_notes(
    base_version: str, messages: Iterable[str], date: str | None = None
) -> tuple[str, str]:
    """Return ``(next_version, markdown)`` for ``messages`` after ``base_version``."""
    commits = list(messages)
    version = next_version(base_version, commits)
    return version, render_release_notes(version, commits, date)
