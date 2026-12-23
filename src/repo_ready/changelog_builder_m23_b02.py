"""Deterministic changelog and next-version builder for Conventional Commits.

``parse_commit`` reads a whole commit message (header, body and footers) as
described by https://www.conventionalcommits.org/ (1.0.0), ``next_version``
derives the next semantic version from a base version and a commit list, and
``render_release_notes`` renders grouped Markdown.  ``build_changelog`` does
all of it in one call.

Version rules:

- from ``1.0.0`` on, a breaking change bumps major, ``feat`` bumps minor and
  any other commit (including non-conventional ones) bumps patch;
- before ``1.0.0`` (``0.y.z``) a breaking change or ``feat`` bumps minor and
  anything else bumps patch; ``1.0.0`` is never reached automatically;
- with no commits the base version is kept.

A ``BREAKING CHANGE`` footer marks a commit as breaking even when its header
is not conventional, so that a breaking change is not released as a patch.
Nothing here reads the clock, the environment or a repository.
"""

from __future__ import annotations

import datetime
import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "ChangelogRelease",
    "ParsedCommit",
    "build_changelog",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()]*)\))?"
    r"(?P<bang>!)?"
    r":[ \t]+(?P<subject>\S.*)$"
)
# ``Token: value`` or ``Token #value``; only BREAKING CHANGE may contain a space.
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING CHANGE|[A-Za-z][A-Za-z0-9-]*)"
    r"(?P<separator>:(?:[ \t]+|$)| #)(?P<value>.*)$"
)
_BREAKING_TOKENS = frozenset({"BREAKING CHANGE", "BREAKING-CHANGE"})
_SEMVER_RE = re.compile(
    r"^v?(?P<major>0|[1-9][0-9]*)\.(?P<minor>0|[1-9][0-9]*)\.(?P<patch>0|[1-9][0-9]*)"
    r"(?:-(?P<prerelease>(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
    r"(?:\.(?:0|[1-9][0-9]*|[0-9]*[A-Za-z-][0-9A-Za-z-]*))*))?"
    r"(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?$"
)
_DATE_RE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")

_GROUP_TITLES = ("Breaking Changes", "Features", "Fixes", "Other Changes")


@dataclass(frozen=True)
class ParsedCommit:
    """One parsed commit message.

    For a non-conventional header ``type`` and ``scope`` are ``None`` and
    ``subject`` is the whole header line.  ``footers`` holds ``(token, value)``
    pairs in message order.
    """

    type: str | None
    subject: str
    scope: str | None = None
    breaking: bool = False
    body: str = ""
    footers: tuple[tuple[str, str], ...] = ()

    @property
    def conventional(self) -> bool:
        """Return whether the header followed the Conventional Commits form."""
        return self.type is not None

    @property
    def breaking_descriptions(self) -> tuple[str, ...]:
        """Return the non-empty values of the breaking-change footers."""
        return tuple(
            value for token, value in self.footers if token in _BREAKING_TOKENS and value
        )


@dataclass(frozen=True)
class ChangelogRelease:
    """Result of :func:`build_changelog`.

    ``bump`` is ``"major"``, ``"minor"``, ``"patch"`` or ``"none"``.
    """

    version: str
    bump: str
    markdown: str
    commits: tuple[ParsedCommit, ...]


def parse_commit(message: str) -> ParsedCommit:
    """Parse a full commit ``message``.

    Footers begin at the first paragraph after the header whose first line is
    a footer token; a footer value runs until the next token.  Raises
    ``TypeError`` if ``message`` is not a string and ``ValueError`` if it is
    blank.
    """
    if not isinstance(message, str):
        raise TypeError("message must be a str")
    lines = message.removeprefix("\ufeff").strip().splitlines()
    if not lines:
        raise ValueError("commit message is blank")

    header, rest = lines[0].strip(), lines[1:]
    start = next(
        (
            index
            for index in range(1, len(rest))
            if not rest[index - 1].strip() and _FOOTER_RE.match(rest[index])
        ),
        len(rest),
    )
    footers = _parse_footers(rest[start:])
    breaking = any(token in _BREAKING_TOKENS for token, _ in footers)
    body = "\n".join(rest[:start]).strip()

    match = _HEADER_RE.match(header)
    if match is None:
        return ParsedCommit(None, header, None, breaking, body, footers)
    return ParsedCommit(
        type=match.group("type").lower(),
        subject=match.group("subject").strip(),
        scope=(match.group("scope") or "").strip() or None,
        breaking=breaking or match.group("bang") is not None,
        body=body,
        footers=footers,
    )


def next_version(base_version: str, commits: Iterable[str | ParsedCommit]) -> str:
    """Return the version that follows ``base_version`` given ``commits``.

    A leading ``v`` and build metadata are accepted and dropped.  A
    pre-release base is finalized (``2.0.0-rc.1`` becomes ``2.0.0``) when its
    core already covers the required bump.  Blank commit strings are ignored.
    Raises ``ValueError`` for an invalid base version.
    """
    return _next_version(base_version, _parsed(commits))[0]


def render_release_notes(
    version: str,
    commits: Iterable[str | ParsedCommit],
    date_iso: str | None = None,
) -> str:
    """Render Markdown release notes for ``version``.

    Sections appear as Breaking Changes, Features, Fixes (``fix``/``perf``)
    and Other Changes; empty ones are omitted.  Entries are sorted by scope
    and subject, so the output does not depend on commit order.  Raises
    ``ValueError`` for an invalid version or ``YYYY-MM-DD`` date.
    """
    match = _match_version(version)
    heading = f"## [{match.string.removeprefix('v')}]"
    if date_iso is not None:
        heading += f" - {_checked_date(date_iso)}"

    grouped: dict[str, list[ParsedCommit]] = {title: [] for title in _GROUP_TITLES}
    for commit in _parsed(commits):
        grouped[_group(commit)].append(commit)

    lines = [heading, ""]
    if not any(grouped.values()):
        lines.append("_No notable changes._")
    for title in _GROUP_TITLES:
        if not grouped[title]:
            continue
        lines += [f"### {title}", ""]
        for commit in sorted(grouped[title], key=_sort_key):
            lines += _render_commit(commit)
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def build_changelog(
    base_version: str,
    commits: Iterable[str | ParsedCommit],
    date_iso: str | None = None,
) -> ChangelogRelease:
    """Parse ``commits``, choose the next version and render its notes."""
    parsed = _parsed(commits)
    version, bump = _next_version(base_version, parsed)
    markdown = render_release_notes(version, parsed, date_iso)
    return ChangelogRelease(version, bump, markdown, tuple(parsed))


def _parse_footers(lines: list[str]) -> tuple[tuple[str, str], ...]:
    footers: list[tuple[str, list[str]]] = []
    for line in lines:
        match = _FOOTER_RE.match(line)
        if match is None:
            footers[-1][1].append(line)
            continue
        value = match.group("value")
        if match.group("separator") == " #":
            value = f"#{value}"
        footers.append((match.group("token"), [value]))
    return tuple((token, "\n".join(value).strip()) for token, value in footers)


def _parsed(commits: Iterable[str | ParsedCommit]) -> list[ParsedCommit]:
    if isinstance(commits, str):
        raise TypeError("commits must be an iterable of messages, not a str")
    parsed: list[ParsedCommit] = []
    for commit in commits:
        if isinstance(commit, ParsedCommit):
            parsed.append(commit)
        elif not isinstance(commit, str):
            raise TypeError(f"expected str or ParsedCommit, got {type(commit).__name__}")
        elif commit.removeprefix("\ufeff").strip():
            parsed.append(parse_commit(commit))
    return parsed


def _match_version(version: str) -> re.Match[str]:
    match = _SEMVER_RE.fullmatch(version.strip()) if isinstance(version, str) else None
    if match is None:
        raise ValueError(f"not a semantic version: {version!r}")
    return match


def _next_version(base_version: str, commits: list[ParsedCommit]) -> tuple[str, str]:
    match = _match_version(base_version)
    major, minor, patch = (int(match.group(part)) for part in ("major", "minor", "patch"))
    prerelease = match.group("prerelease")

    if not commits:
        kept = match.string.removeprefix("v").partition("+")[0]
        return kept, "none"

    breaking = any(commit.breaking for commit in commits)
    feature = any(commit.type == "feat" for commit in commits)
    if breaking and major > 0:
        if not (prerelease and minor == 0 and patch == 0):
            major += 1
        return f"{major}.0.0", "major"
    if breaking or feature:
        if not (prerelease and patch == 0):
            minor += 1
        return f"{major}.{minor}.0", "minor"
    if not prerelease:
        patch += 1
    return f"{major}.{minor}.{patch}", "patch"


def _checked_date(date_iso: str) -> str:
    if isinstance(date_iso, str) and _DATE_RE.fullmatch(date_iso):
        try:
            return datetime.date.fromisoformat(date_iso).isoformat()
        except ValueError:
            pass
    raise ValueError(f"not an ISO date (YYYY-MM-DD): {date_iso!r}")


def _group(commit: ParsedCommit) -> str:
    if commit.breaking:
        return "Breaking Changes"
    if commit.type == "feat":
        return "Features"
    if commit.type in ("fix", "perf"):
        return "Fixes"
    return "Other Changes"


def _sort_key(commit: ParsedCommit) -> tuple[str, str, str, tuple[str, ...]]:
    return (
        _one_line(commit.scope or ""),
        _one_line(commit.subject),
        commit.type or "",
        commit.breaking_descriptions,
    )


def _render_commit(commit: ParsedCommit) -> list[str]:
    scope = f"**{_one_line(commit.scope)}:** " if commit.scope else ""
    lines = [f"- {scope}{_one_line(commit.subject)}"]
    lines += [f"  - {_one_line(text)}" for text in commit.breaking_descriptions]
    return lines


def _one_line(text: str) -> str:
    return " ".join(text.split())
