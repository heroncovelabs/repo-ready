"""Conventional Commits parser and SemVer changelog / next-version builder.

``parse_commit`` reads a full commit message (header, body and footers),
``next_version`` derives the next semantic version from a base version and a
commit list, and ``render_release_notes`` renders Markdown grouped into
Breaking Changes, Features, Fixes and Other Changes.  ``build_changelog`` does
both in one call.

Version rules:

* From ``1.0.0`` on: breaking bumps major, ``feat`` bumps minor, anything else
  bumps patch.
* Before ``1.0.0`` (``0.x``): breaking and ``feat`` both bump minor, anything
  else bumps patch.  ``1.0.0`` is never reached automatically.

Non-conventional commits are kept, count as other changes (patch) and are only
breaking when they carry a breaking footer.  Blank messages are ignored.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()]*)\))?"
    r"(?P<bang>!)?"
    r":[ \t]+(?P<subject>\S.*)$"
)
# A footer is ``Token: value`` or ``Token #value``.
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING CHANGE|[A-Za-z][A-Za-z0-9-]*)(?::(?:[ \t]+|$)| #)(?P<value>.*)$"
)
_BREAKING_TOKENS = frozenset({"BREAKING CHANGE", "BREAKING-CHANGE"})
_SEMVER_RE = re.compile(
    r"v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)"
    r"(?:-(?:0|[1-9]\d*|\d*[A-Za-z-][0-9A-Za-z-]*)"
    r"(?:\.(?:0|[1-9]\d*|\d*[A-Za-z-][0-9A-Za-z-]*))*)?"
    r"(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?",
    re.ASCII,
)

GROUP_TITLES = ("Breaking Changes", "Features", "Fixes", "Other Changes")


@dataclass(frozen=True)
class Commit:
    """One parsed commit message.

    ``type`` is lower-cased and ``None`` for non-conventional commits, whose
    ``subject`` is the whole first line.  ``scope`` is ``None`` when absent or
    blank.  ``breaking`` is true for a ``!`` marker or a breaking footer, and
    ``breaking_notes`` holds the non-empty footer texts in message order.
    """

    subject: str
    type: str | None = None
    scope: str | None = None
    breaking: bool = False
    breaking_notes: tuple[str, ...] = ()

    @property
    def group(self) -> str:
        """Return the release notes group title this commit belongs to."""
        if self.breaking:
            return "Breaking Changes"
        if self.type == "feat":
            return "Features"
        if self.type in ("fix", "perf"):
            return "Fixes"
        return "Other Changes"


def parse_commit(message: str) -> Commit:
    """Parse one commit ``message`` into a :class:`Commit`.

    Footers start at the first line that follows a blank line and looks like
    a footer.  ``BREAKING CHANGE`` and ``BREAKING-CHANGE`` must be upper-case.

    Raises ``TypeError`` if ``message`` is not a string.
    """
    if not isinstance(message, str):
        raise TypeError(f"commit message must be a string, got {type(message).__name__}")
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    notes = _breaking_footers(lines[1:])
    breaking = bool(notes)
    footer_notes = tuple(note for note in notes if note)

    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(subject=header, breaking=breaking, breaking_notes=footer_notes)
    return Commit(
        subject=match.group("subject").strip(),
        type=match.group("type").lower(),
        scope=(match.group("scope") or "").strip() or None,
        breaking=breaking or match.group("bang") is not None,
        breaking_notes=footer_notes,
    )


def next_version(base_version: str, commits: Iterable[str | Commit]) -> str:
    """Return the ``MAJOR.MINOR.PATCH`` version following ``base_version``.

    A leading ``v`` and pre-release or build metadata are accepted and dropped.
    With no (non-blank) commits the version is not bumped.  See the module
    docstring for the bump rules.

    Raises ``ValueError`` if ``base_version`` is not a semantic version and
    ``TypeError`` for an invalid commit list.
    """
    match = (
        _SEMVER_RE.fullmatch(base_version.strip()) if isinstance(base_version, str) else None
    )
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

    Groups appear in :data:`GROUP_TITLES` order, empty groups are omitted and
    commits keep their input order within a group.  Breaking footer texts are
    nested under their commit.

    Raises ``ValueError`` for a blank version and ``TypeError`` for an invalid
    commit list.
    """
    if not isinstance(version, str) or not version.strip():
        raise ValueError("version must be a non-empty string")
    parsed = _parsed(commits)

    lines = [f"## {_one_line(version)}", ""]
    if not parsed:
        lines.append("_No notable changes._")
    for title in GROUP_TITLES:
        members = [commit for commit in parsed if commit.group == title]
        if not members:
            continue
        lines += [f"### {title}", ""]
        for commit in members:
            prefix = f"**{_one_line(commit.scope)}:** " if commit.scope else ""
            lines.append(f"- {prefix}{_one_line(commit.subject)}")
            lines += [f"  - {_one_line(note)}" for note in commit.breaking_notes]
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def build_changelog(base_version: str, commits: Iterable[str | Commit]) -> tuple[str, str]:
    """Return ``(next_version, release_notes)`` for ``commits``.

    Raises the same errors as :func:`next_version`.
    """
    parsed = _parsed(commits)
    version = next_version(base_version, parsed)
    return version, render_release_notes(version, parsed)


def _parsed(commits: Iterable[str | Commit]) -> list[Commit]:
    """Parse string items and drop blank, non-breaking commits."""
    if isinstance(commits, str):
        raise TypeError("commits must be an iterable of messages, not a single string")
    parsed = [item if isinstance(item, Commit) else parse_commit(item) for item in commits]
    return [commit for commit in parsed if commit.subject or commit.breaking]


def _breaking_footers(lines: list[str]) -> list[str]:
    """Return the text of each breaking footer found in ``lines``."""
    footers: list[tuple[str, list[str]]] = []
    previous_blank = False
    for line in lines:
        match = _FOOTER_RE.match(line.rstrip())
        if match is not None and (footers or previous_blank):
            footers.append((match.group("token"), [match.group("value")]))
        elif footers:
            footers[-1][1].append(line)
        previous_blank = not line.strip()
    return [_one_line(" ".join(value)) for token, value in footers if token in _BREAKING_TOKENS]


def _one_line(text: str) -> str:
    return " ".join(text.split())
