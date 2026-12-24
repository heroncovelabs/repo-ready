"""Conventional Commits parser and deterministic SemVer changelog builder.

``parse_commit`` turns a full commit message into a :class:`Commit`,
``next_version`` derives the next semantic version from a base version and a
commit list, ``render_release_notes`` renders grouped Markdown release notes,
and ``build_release`` does both at once.

Version rules: from ``1.0.0`` onwards a breaking change bumps the major
version, a ``feat`` bumps the minor version and anything else bumps the patch
version.  Before ``1.0.0`` (major ``0``) a breaking change bumps the minor
version instead, so ``1.0.0`` is never reached automatically; ``feat`` still
bumps the minor version and anything else the patch version.

Messages that do not follow Conventional Commits are kept as other changes.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

# ``type(scope)!: subject`` per https://www.conventionalcommits.org/.
_HEADER_RE = re.compile(
    r"(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()]*)\))?"
    r"(?P<bang>!)?"
    r":[ \t]+(?P<subject>\S.*)"
)
# A footer line: ``Token: value`` or ``Token #value``.
_FOOTER_RE = re.compile(
    r"(?P<token>BREAKING CHANGE|[A-Za-z][A-Za-z0-9-]*)(?::(?:[ \t]+|$)| #)(?P<value>.*)"
)
_SEMVER_RE = re.compile(
    r"v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)"
    r"(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?",
    re.ASCII,
)
_BREAKING_TOKENS = frozenset({"BREAKING CHANGE", "BREAKING-CHANGE"})

# Display order of the release note groups.
GROUP_TITLES = ("Breaking Changes", "Features", "Fixes", "Other Changes")


@dataclass(frozen=True)
class Commit:
    """One parsed commit message.

    ``type`` is lower-cased, and is ``None`` for a non-conventional message,
    whose ``subject`` is then its whole first line.  ``scope`` is ``None`` when
    absent or blank.  ``breaking_notes`` holds the text of each
    ``BREAKING CHANGE`` footer, in message order.
    """

    type: str | None
    subject: str
    scope: str | None = None
    breaking: bool = False
    breaking_notes: tuple[str, ...] = ()

    @property
    def conventional(self) -> bool:
        """Return whether the message followed Conventional Commits."""
        return self.type is not None

    @property
    def group(self) -> str:
        """Return the release note group title this commit belongs to."""
        if self.breaking:
            return "Breaking Changes"
        if self.type == "feat":
            return "Features"
        if self.type == "fix":
            return "Fixes"
        return "Other Changes"


@dataclass(frozen=True)
class Release:
    """The next version and its Markdown release notes."""

    version: str
    notes: str


def parse_commit(message: str) -> Commit:
    """Parse one full commit ``message`` (header, body and footers).

    A ``!`` in the header or a ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:``
    footer marks a conventional commit as breaking.  Footers must be separated
    from the header or body by a blank line.  A non-conventional message is
    returned with ``type=None`` and is never breaking.

    Raises ``TypeError`` if ``message`` is not a string and ``ValueError`` if
    it is blank.
    """
    if not isinstance(message, str):
        raise TypeError(f"commit message must be a string, got {type(message).__name__}")
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message must not be blank")
    header = lines[0].strip()
    match = _HEADER_RE.fullmatch(header)
    if match is None:
        return Commit(type=None, subject=header)
    notes, footer_breaking = _breaking_footers(lines)
    return Commit(
        type=match.group("type").lower(),
        subject=match.group("subject").strip(),
        scope=(match.group("scope") or "").strip() or None,
        breaking=match.group("bang") is not None or footer_breaking,
        breaking_notes=notes,
    )


def next_version(base_version: str, commits: Iterable[str | Commit]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version after ``base_version``.

    ``commits`` holds commit messages or already parsed :class:`Commit` values.
    With no commits the base version is returned.  A leading ``v`` and any
    pre-release or build metadata are accepted but dropped from the result.

    Raises ``ValueError`` if ``base_version`` is not a semantic version or a
    message is blank, and ``TypeError`` for wrongly typed input.
    """
    if not isinstance(base_version, str):
        raise TypeError(f"base version must be a string, got {type(base_version).__name__}")
    match = _SEMVER_RE.fullmatch(base_version.strip())
    if match is None:
        raise ValueError(f"not a semantic version: {base_version!r}")
    major, minor, patch = (int(match.group(part)) for part in ("major", "minor", "patch"))

    groups = {commit.group for commit in _parsed(commits)}
    if "Breaking Changes" in groups and major > 0:
        return f"{major + 1}.0.0"
    if "Breaking Changes" in groups or "Features" in groups:
        return f"{major}.{minor + 1}.0"
    if groups:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def render_release_notes(version: str, commits: Iterable[str | Commit]) -> str:
    """Render Markdown release notes for ``version``.

    Commits are grouped under Breaking Changes, Features, Fixes and Other
    Changes (in that order, empty groups omitted) and keep their input order
    within a group.  Breaking footer text is nested under its commit.

    Raises ``ValueError`` for a blank version or message, and ``TypeError``
    for wrongly typed input.
    """
    if not isinstance(version, str):
        raise TypeError(f"version must be a string, got {type(version).__name__}")
    if not version.strip():
        raise ValueError("version must not be blank")

    grouped: dict[str, list[Commit]] = {title: [] for title in GROUP_TITLES}
    for commit in _parsed(commits):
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


def build_release(base_version: str, commits: Iterable[str | Commit]) -> Release:
    """Return the next version after ``base_version`` with its release notes.

    Raises the same errors as :func:`next_version`.
    """
    parsed = _parsed(commits)
    version = next_version(base_version, parsed)
    return Release(version=version, notes=render_release_notes(version, parsed))


def _breaking_footers(lines: list[str]) -> tuple[tuple[str, ...], bool]:
    """Return the ``BREAKING CHANGE`` footer texts and whether any was found."""
    footers: list[tuple[str, list[str]]] = []
    for index in range(1, len(lines)):
        line = lines[index].rstrip()
        match = _FOOTER_RE.fullmatch(line)
        # The footer section opens with a footer line that follows a blank line;
        # after that, non-footer lines continue the previous footer's value.
        if match and (footers or not lines[index - 1].strip()):
            footers.append((match.group("token"), [match.group("value")]))
        elif footers:
            footers[-1][1].append(line)
    breaking = [value for token, value in footers if token in _BREAKING_TOKENS]
    notes = tuple(note for note in (_one_line(" ".join(value)) for value in breaking) if note)
    return notes, bool(breaking)


def _parsed(commits: Iterable[str | Commit]) -> list[Commit]:
    if isinstance(commits, str):
        raise TypeError("commits must be a list of messages, not a single string")
    return [item if isinstance(item, Commit) else parse_commit(item) for item in commits]


def _render_commit(commit: Commit) -> list[str]:
    subject = _one_line(commit.subject)
    if commit.scope:
        subject = f"**{_one_line(commit.scope)}:** {subject}"
    return [f"- {subject}"] + [f"  - {_one_line(note)}" for note in commit.breaking_notes]


def _one_line(text: str) -> str:
    return " ".join(text.split())
