"""Conventional Commits parser and deterministic SemVer release builder.

``parse_commit`` splits a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ specification into its type,
optional scope, breaking-change marker (``!`` or a ``BREAKING CHANGE:`` /
``BREAKING-CHANGE:`` footer) and subject.  Messages whose header does not
match the specification are kept as non-conventional commits.

``next_version`` computes the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of parsed commits:

- ``>= 1.0.0``: breaking change -> major, ``feat`` -> minor, ``fix`` -> patch;
- ``0.x.y`` (pre-1.0, where the public API is not yet stable): breaking
  change -> minor, ``feat`` or ``fix`` -> patch;
- no breaking change, ``feat`` or ``fix`` -> the base version is unchanged.

``render_release_notes`` renders grouped Markdown ordered as breaking
changes, features, bug fixes and other changes.  Entries inside each group
are sorted, so the output does not depend on the order of the input commits.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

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
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?: (?P<subject>.*\S)\s*$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<text>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?:: | #)")
_VERSION_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_MAJOR, _MINOR, _PATCH = "major", "minor", "patch"


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` and ``scope`` are ``None`` for non-conventional commits, whose
    ``subject`` is the first line of the message.  ``breaking_note`` holds
    the ``BREAKING CHANGE`` footer text, if any.
    """

    subject: str
    type: str | None = None
    scope: str | None = None
    breaking: bool = False
    breaking_note: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


@dataclass(frozen=True)
class Release:
    """The outcome of :func:`build_release`."""

    version: str
    notes: str


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a single commit message into a :class:`ConventionalCommit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(subject=header)

    scope = (match.group("scope") or "").strip() or None
    note = _breaking_footer(lines[1:])
    return ConventionalCommit(
        subject=match.group("subject").strip(),
        type=match.group("type").lower(),
        scope=scope,
        breaking=bool(match.group("bang")) or note is not None,
        breaking_note=note or None,
    )


def _breaking_footer(body: Sequence[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, or ``None`` if absent.

    The footer value continues over following lines until a blank line or
    another footer token.  An empty string means the footer has no text.
    """
    for index, line in enumerate(body):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("text").strip()]
        for continuation in body[index + 1 :]:
            if not continuation.strip() or _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def bump_level(commits: Iterable[ConventionalCommit]) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` (no release).

    This is the bump for a stable (``>= 1.0.0``) version; see
    :func:`next_version` for how it maps onto ``0.x`` versions.
    """
    level = None
    for commit in commits:
        if not commit.conventional:
            continue
        if commit.breaking:
            return _MAJOR
        if commit.type == "feat":
            level = _MINOR
        elif commit.type == "fix" and level is None:
            level = _PATCH
    return level


def next_version(base: str, commits: Iterable[ConventionalCommit]) -> str:
    """Compute the next version after ``base`` (``X.Y.Z``, optional ``v``)."""
    match = _VERSION_RE.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(part) for part in match.groups())

    level = bump_level(commits)
    if major == 0:
        level = {_MAJOR: _MINOR, _MINOR: _PATCH}.get(level, level)

    if level == _MAJOR:
        return f"{major + 1}.0.0"
    if level == _MINOR:
        return f"{major}.{minor + 1}.0"
    if level == _PATCH:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _entry(text: str, label: str | None) -> str:
    return f"- **{label}:** {text}" if label else f"- {text}"


def _sorted_entries(entries: Iterable[str]) -> list[str]:
    return sorted(entries, key=lambda entry: (entry.lower(), entry))


def render_release_notes(version: str, commits: Iterable[ConventionalCommit]) -> str:
    """Render grouped Markdown release notes for ``version``.

    Breaking commits are listed under "Breaking Changes" (with the footer
    text when present) and also under their own type group.  Empty groups
    are omitted.
    """
    breaking: list[str] = []
    features: list[str] = []
    fixes: list[str] = []
    other: list[str] = []
    for commit in commits:
        if not commit.conventional:
            other.append(_entry(commit.subject, None))
            continue
        if commit.breaking:
            breaking.append(_entry(commit.breaking_note or commit.subject, commit.scope))
        if commit.type == "feat":
            features.append(_entry(commit.subject, commit.scope))
        elif commit.type == "fix":
            fixes.append(_entry(commit.subject, commit.scope))
        else:
            label = f"{commit.type}({commit.scope})" if commit.scope else commit.type
            other.append(_entry(commit.subject, label))

    lines = [f"## {version}"]
    groups = (
        ("Breaking Changes", breaking),
        ("Features", features),
        ("Bug Fixes", fixes),
        ("Other Changes", other),
    )
    for title, entries in groups:
        if entries:
            lines += ["", f"### {title}", "", *_sorted_entries(entries)]
    if len(lines) == 1:
        lines += ["", "No changes."]
    return "\n".join(lines) + "\n"


def build_release(base: str, messages: Iterable[str]) -> Release:
    """Parse ``messages`` and return the next version with its release notes."""
    commits = [parse_commit(message) for message in messages]
    version = next_version(base, commits)
    return Release(version=version, notes=render_release_notes(version, commits))
