"""Conventional Commits parser and deterministic SemVer release builder.

``parse_commit`` splits a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ specification into its type,
optional scope, breaking marker (``!`` in the header or a
``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footer) and subject.  Messages
whose header does not match the convention are kept as non-conventional
commits so they still show up in the release notes.

``next_version`` derives the next semantic version from a base version and a
list of commits:

- ``>= 1.0.0``: breaking change -> major, ``feat`` -> minor, ``fix`` -> patch;
- ``0.x.y`` (pre-1.0): breaking change -> minor, ``feat`` -> minor,
  ``fix`` -> patch, so a breaking change never silently publishes ``1.0.0``.

Commits that do not warrant a release leave the version unchanged.

``render_release_notes`` produces Markdown grouped into Breaking Changes,
Features, Fixes and Other Changes (in that order).  Entries inside a section
are sorted by scope and text, so the output does not depend on commit order.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional

__all__ = [
    "ConventionalCommit",
    "Release",
    "bump_level",
    "build_release",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<text>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9-]*|BREAKING CHANGE)(?:: | #)")
_VERSION_RE = re.compile(
    r"^(?P<prefix>v?)(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_MAJOR, _MINOR, _PATCH = "major", "minor", "patch"
_RANK = {None: 0, _PATCH: 1, _MINOR: 2, _MAJOR: 3}


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` is ``None`` for messages that do not follow the convention; their
    whole first line is then kept as ``subject``.
    """

    type: Optional[str]
    scope: Optional[str]
    subject: str
    breaking: bool = False
    breaking_description: Optional[str] = None
    body: str = ""

    @property
    def is_conventional(self) -> bool:
        return self.type is not None


@dataclass(frozen=True)
class Release:
    """The outcome of :func:`build_release`."""

    version: str
    bump: Optional[str]
    notes: str


def parse_commit(message: str) -> ConventionalCommit:
    """Parse one commit message; raise ``ValueError`` if it is blank."""
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message is empty")
    header = lines[0].strip()
    body_lines = lines[1:]
    body = "\n".join(body_lines).strip()

    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(type=None, scope=None, subject=header, body=body)

    footer = _breaking_footer(body_lines)
    scope = match.group("scope")
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or footer is not None,
        breaking_description=footer or None,
        body=body,
    )


def _breaking_footer(body_lines: list[str]) -> Optional[str]:
    """Return the text of a ``BREAKING CHANGE`` footer, or ``None``.

    The footer value continues over following lines until a blank line or the
    next footer token.
    """
    for index, line in enumerate(body_lines):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("text").strip()]
        for continuation in body_lines[index + 1 :]:
            if not continuation.strip() or _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def bump_level(commits: Iterable[ConventionalCommit]) -> Optional[str]:
    """Return the highest bump (``"major"``/``"minor"``/``"patch"``) implied by
    ``commits`` under post-1.0 rules, or ``None`` if none is warranted."""
    level: Optional[str] = None
    for commit in commits:
        if commit.breaking:
            candidate: Optional[str] = _MAJOR
        elif commit.type == "feat":
            candidate = _MINOR
        elif commit.type == "fix":
            candidate = _PATCH
        else:
            candidate = None
        if _RANK[candidate] > _RANK[level]:
            level = candidate
    return level


def next_version(base_version: str, commits: Iterable[ConventionalCommit]) -> str:
    """Return the version following ``base_version`` (``MAJOR.MINOR.PATCH``,
    optionally prefixed with ``v``, which is preserved)."""
    return _next(base_version, bump_level(commits))[0]


def _next(base_version: str, level: Optional[str]) -> tuple[str, Optional[str]]:
    match = _VERSION_RE.match(base_version.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base_version!r}")
    major, minor, patch = (int(match.group(k)) for k in ("major", "minor", "patch"))

    if major == 0 and level == _MAJOR:
        level = _MINOR
    if level == _MAJOR:
        major, minor, patch = major + 1, 0, 0
    elif level == _MINOR:
        minor, patch = minor + 1, 0
    elif level == _PATCH:
        patch += 1
    return f"{match.group('prefix')}{major}.{minor}.{patch}", level


def render_release_notes(
    version: str,
    commits: Iterable[ConventionalCommit],
    date: Optional[str] = None,
) -> str:
    """Render grouped Markdown release notes for ``version``.

    Each commit appears in exactly one section: breaking commits under
    Breaking Changes, then ``feat`` under Features, ``fix`` under Fixes and
    everything else (including non-conventional commits) under Other Changes.
    Empty sections are omitted.
    """
    sections: dict[str, list[tuple[str, str]]] = {
        "Breaking Changes": [],
        "Features": [],
        "Fixes": [],
        "Other Changes": [],
    }
    for commit in commits:
        scope = commit.scope or ""
        if commit.breaking:
            text = commit.breaking_description or commit.subject
            sections["Breaking Changes"].append((scope, _entry(commit.scope, text)))
        elif commit.type == "feat":
            sections["Features"].append((scope, _entry(commit.scope, commit.subject)))
        elif commit.type == "fix":
            sections["Fixes"].append((scope, _entry(commit.scope, commit.subject)))
        else:
            text = f"{commit.type}: {commit.subject}" if commit.type else commit.subject
            sections["Other Changes"].append((scope, _entry(commit.scope, text)))

    heading = f"## {version}" + (f" ({date})" if date else "")
    lines = [heading]
    for title, entries in sections.items():
        if not entries:
            continue
        lines += ["", f"### {title}", ""]
        lines += [f"- {entry}" for _, entry in sorted(entries)]
    return "\n".join(lines) + "\n"


def _entry(scope: Optional[str], text: str) -> str:
    return f"**{scope}:** {text}" if scope else text


def build_release(
    base_version: str,
    messages: Iterable[str],
    date: Optional[str] = None,
) -> Release:
    """Parse ``messages`` and return the next version with its release notes."""
    commits = [parse_commit(message) for message in messages]
    version, level = _next(base_version, bump_level(commits))
    return Release(version=version, bump=level, notes=render_release_notes(version, commits, date))
