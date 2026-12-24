"""Conventional Commits parser and deterministic changelog / version builder.

``parse_commit`` turns a full commit message into a :class:`ParsedCommit`,
``next_version`` derives the next SemVer version from a base version and a
list of commits, and ``render_release_notes`` renders grouped Markdown notes.
``build_release`` does both of the latter in one call.

Version rules:

* From ``1.0.0`` on, a breaking change bumps major, a feature bumps minor and
  any other commit bumps patch.
* Before ``1.0.0`` (``0.y.z``), a breaking change or a feature bumps minor and
  any other commit bumps patch; ``1.0.0`` is never reached automatically.
* With no commits the base ``MAJOR.MINOR.PATCH`` is returned unchanged.

Non-conventional commits are kept, and count as "other" changes.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

# ``type(scope)!: subject`` per https://www.conventionalcommits.org/.
_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()]*)\))?"
    r"(?P<bang>!)?"
    r":[ \t]+(?P<subject>\S.*)$"
)
# A footer starts with ``Token: value`` or ``Token #value``.
_FOOTER_RE = re.compile(r"^(?:BREAKING CHANGE|[A-Za-z][A-Za-z0-9-]*)(?::(?:[ \t]|$)| #)")
# The breaking footer token is case-sensitive; the hyphenated form is a synonym.
_BREAKING_RE = re.compile(r"^BREAKING[ -]CHANGE:(?:[ \t]+|$)(?P<value>.*)$")
_SEMVER_RE = re.compile(
    r"v?(?P<major>0|[1-9][0-9]*)\.(?P<minor>0|[1-9][0-9]*)\.(?P<patch>0|[1-9][0-9]*)"
    r"(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?"
)

FEATURE_TYPES = frozenset({"feat"})
FIX_TYPES = frozenset({"fix", "perf"})

# Display order of the release note groups.
GROUP_TITLES = ("Breaking Changes", "Features", "Fixes", "Other Changes")


@dataclass(frozen=True)
class ParsedCommit:
    """One parsed commit message.

    ``type`` is lower-cased, and ``None`` for a non-conventional commit, whose
    ``subject`` is then its whole first line.  ``scope`` is ``None`` when
    absent or blank.  ``breaking`` is true for a ``!`` marker or a
    ``BREAKING CHANGE`` footer; ``breaking_description`` holds the footer text.
    """

    subject: str
    type: str | None = None
    scope: str | None = None
    breaking: bool = False
    breaking_description: str | None = None

    @property
    def conventional(self) -> bool:
        """Return whether the header followed the Conventional Commits form."""
        return self.type is not None

    @property
    def group(self) -> str:
        """Return the release note group title this commit belongs to."""
        if self.breaking:
            return "Breaking Changes"
        if self.type in FEATURE_TYPES:
            return "Features"
        if self.type in FIX_TYPES:
            return "Fixes"
        return "Other Changes"


@dataclass(frozen=True)
class Release:
    """The next version and its Markdown release notes."""

    version: str
    notes: str


def parse_commit(message: str) -> ParsedCommit:
    """Parse one full commit ``message`` (header, body and footers).

    Raises ``TypeError`` if ``message`` is not a string and ``ValueError`` if
    it is blank.
    """
    if not isinstance(message, str):
        raise TypeError(f"commit message must be str, got {type(message).__name__}")
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message must not be blank")

    header = lines[0].strip()
    footer_breaking, description = _breaking_footer(lines[1:])
    match = _HEADER_RE.match(header)
    if match is None:
        return ParsedCommit(
            subject=header,
            breaking=footer_breaking,
            breaking_description=description,
        )
    return ParsedCommit(
        subject=match.group("subject").strip(),
        type=match.group("type").lower(),
        scope=(match.group("scope") or "").strip() or None,
        breaking=match.group("bang") is not None or footer_breaking,
        breaking_description=description,
    )


def next_version(base_version: str, commits: Iterable[str | ParsedCommit]) -> str:
    """Return the ``MAJOR.MINOR.PATCH`` version following ``base_version``.

    A leading ``v`` and pre-release or build metadata on ``base_version`` are
    accepted but dropped from the result.  See the module docstring for the
    bump rules.

    Raises ``ValueError`` for an invalid version or a blank commit message and
    ``TypeError`` for wrongly typed arguments.
    """
    if not isinstance(base_version, str):
        raise TypeError(f"base_version must be str, got {type(base_version).__name__}")
    match = _SEMVER_RE.fullmatch(base_version.strip())
    if match is None:
        raise ValueError(f"not a semantic version: {base_version!r}")
    major, minor, patch = (int(match.group(part)) for part in ("major", "minor", "patch"))

    groups = {commit.group for commit in _parsed(commits)}
    breaking = "Breaking Changes" in groups
    if breaking and major > 0:
        return f"{major + 1}.0.0"
    if breaking or "Features" in groups:
        return f"{major}.{minor + 1}.0"
    if groups:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def render_release_notes(version: str, commits: Iterable[str | ParsedCommit]) -> str:
    """Render Markdown release notes for ``version``.

    Groups appear as Breaking Changes, Features, Fixes, then Other Changes
    (empty groups omitted), and keep input order within a group.

    Raises ``ValueError`` for a blank version or commit message and
    ``TypeError`` for wrongly typed arguments.
    """
    if not isinstance(version, str):
        raise TypeError(f"version must be str, got {type(version).__name__}")
    if not version.strip():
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
            lines += _render_commit(commit)
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def build_release(base_version: str, commits: Iterable[str | ParsedCommit]) -> Release:
    """Return the next version and its release notes for ``commits``.

    Raises the same errors as :func:`next_version`.
    """
    parsed = _parsed(commits)
    version = next_version(base_version, parsed)
    return Release(version=version, notes=render_release_notes(version, parsed))


def _breaking_footer(lines: list[str]) -> tuple[bool, str | None]:
    """Find breaking footers in the ``lines`` following the header.

    The footer section starts at the first footer line that follows a blank
    line.  A footer value continues until the next footer line.
    """
    in_footers = False
    after_blank = False
    collecting = False
    found = False
    values: list[str] = []
    for raw in lines:
        line = raw.rstrip()
        if not in_footers:
            in_footers = after_blank and _FOOTER_RE.match(line) is not None
            after_blank = not line
            if not in_footers:
                continue
        match = _BREAKING_RE.match(line)
        if match is not None:
            found = collecting = True
            values.append(match.group("value"))
        elif _FOOTER_RE.match(line):
            collecting = False
        elif collecting:
            values.append(line)
    return found, _one_line(" ".join(values)) or None


def _parsed(commits: Iterable[str | ParsedCommit]) -> list[ParsedCommit]:
    if isinstance(commits, str):
        raise TypeError("commits must be an iterable of commits, not a single str")
    return [c if isinstance(c, ParsedCommit) else parse_commit(c) for c in commits]


def _render_commit(commit: ParsedCommit) -> list[str]:
    subject = _one_line(commit.subject)
    if commit.scope:
        subject = f"**{_one_line(commit.scope)}:** {subject}"
    lines = [f"- {subject}"]
    if commit.breaking_description:
        lines.append(f"  - {_one_line(commit.breaking_description)}")
    return lines


def _one_line(text: str) -> str:
    return " ".join(text.split())
