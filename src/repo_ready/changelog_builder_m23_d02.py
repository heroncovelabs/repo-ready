"""Conventional Commits parser and deterministic SemVer changelog builder.

``parse_commit`` turns a full commit message into a :class:`ParsedCommit`,
``next_version`` derives the next semantic version from a list of messages,
``render_release_notes`` renders grouped Markdown, and ``build_changelog``
does both at once.

Version bumps, taking the highest that applies across all commits:

==================  ================  ================
Commits contain     base ``>= 1.0.0``  base ``0.y.z``
==================  ================  ================
a breaking change   major             minor
a ``feat``          minor             minor
anything else       patch             patch
no commits          unchanged         unchanged
==================  ================  ================

Before 1.0.0 a breaking change never promotes the version to 1.0.0.

Messages that are not Conventional Commits are kept and listed under
"Other Changes".  A ``BREAKING CHANGE`` footer is honoured on them too, so a
declared break is never released as a patch.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "ChangelogResult",
    "ParsedCommit",
    "build_changelog",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

# ``type(scope)!: subject`` per https://www.conventionalcommits.org/.
_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()]*[^()\s][^()]*)\))?"
    r"(?P<bang>!)?"
    r":[ \t]+(?P<subject>\S.*)$"
)
# A git trailer style footer: ``Token: value`` or ``Token #value``.
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING CHANGE|[A-Za-z][A-Za-z0-9-]*)(?::(?:[ \t]+|$)| #)(?P<value>.*)$"
)
_BREAKING_TOKENS = frozenset({"BREAKING CHANGE", "BREAKING-CHANGE"})

_NUMBER = r"(?:0|[1-9][0-9]*)"
_PRE_ID = rf"(?:{_NUMBER}|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_SEMVER_RE = re.compile(
    rf"v?(?P<major>{_NUMBER})\.(?P<minor>{_NUMBER})\.(?P<patch>{_NUMBER})"
    rf"(?:-{_PRE_ID}(?:\.{_PRE_ID})*)?"
    r"(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?"
)

_GROUP_TITLES = ("Breaking Changes", "Features", "Fixes", "Other Changes")
_FIX_TYPES = frozenset({"fix", "perf"})


@dataclass(frozen=True)
class ParsedCommit:
    """One parsed commit message.

    ``type`` is lower-cased and is ``None`` for a non-conventional commit, in
    which case ``subject`` is the whole first line.  ``scope`` is ``None`` when
    absent.  ``breaking`` is true for a ``!`` marker or a ``BREAKING CHANGE``
    footer, and ``breaking_description`` holds the footer text, if any.
    """

    type: str | None
    subject: str
    scope: str | None = None
    breaking: bool = False
    breaking_description: str | None = None

    @property
    def conventional(self) -> bool:
        """Return whether the header followed the Conventional Commits format."""
        return self.type is not None

    @property
    def group(self) -> str:
        """Return the release notes group title this commit belongs to."""
        if self.breaking:
            return "Breaking Changes"
        if self.type == "feat":
            return "Features"
        if self.type in _FIX_TYPES:
            return "Fixes"
        return "Other Changes"


@dataclass(frozen=True)
class ChangelogResult:
    """The next version and the Markdown release notes for it."""

    version: str
    notes: str


def parse_commit(message: str) -> ParsedCommit:
    """Parse one full commit ``message`` (header, body and footers).

    Footers are only recognised in paragraphs after the header, so a mention of
    ``BREAKING CHANGE`` in the middle of body text does not count.

    Raises ``TypeError`` if ``message`` is not a string and ``ValueError`` if it
    is blank.
    """
    if not isinstance(message, str):
        raise TypeError(f"commit message must be a string, got {type(message).__name__}")
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message must not be blank")

    header = lines[0].strip()
    description = _breaking_footer(lines[1:])
    match = _HEADER_RE.match(header)
    if match is None:
        return ParsedCommit(
            type=None,
            subject=header,
            breaking=description is not None,
            breaking_description=description or None,
        )
    scope = match.group("scope")
    return ParsedCommit(
        type=match.group("type").lower(),
        subject=match.group("subject").strip(),
        scope=scope.strip() if scope else None,
        breaking=match.group("bang") is not None or description is not None,
        breaking_description=description or None,
    )


def next_version(base_version: str, messages: Iterable[str]) -> str:
    """Return the ``MAJOR.MINOR.PATCH`` version following ``base_version``.

    See the module docstring for the bump rules.  A leading ``v`` and any
    pre-release or build metadata on ``base_version`` are accepted but dropped
    from the result.

    Raises ``ValueError`` for an invalid version or a blank message, and
    ``TypeError`` if ``messages`` is a single string or holds a non-string.
    """
    return _bump(base_version, _parse_all(messages))


def render_release_notes(version: str, messages: Iterable[str]) -> str:
    """Render Markdown release notes for ``version``.

    Groups appear as Breaking Changes, Features, Fixes, then Other Changes,
    with empty groups omitted.  Commits keep their input order within a group.
    The heading uses ``version`` without any leading ``v``.

    Raises the same errors as :func:`next_version`.
    """
    _match_version(version)
    return _render(version.removeprefix("v"), _parse_all(messages))


def build_changelog(base_version: str, messages: Iterable[str]) -> ChangelogResult:
    """Compute the next version and render its release notes.

    Raises the same errors as :func:`next_version`.
    """
    commits = _parse_all(messages)
    version = _bump(base_version, commits)
    return ChangelogResult(version=version, notes=_render(version, commits))


def _breaking_footer(lines: list[str]) -> str | None:
    """Return the breaking footer text, or ``None`` if there is no such footer."""
    found = False
    parts: list[str] = []
    in_footers = False
    collecting = False
    after_blank = False
    for line in lines:
        text = line.rstrip()
        if not text:
            after_blank = True
            collecting = False
            continue
        match = _FOOTER_RE.match(text)
        if match and (in_footers or after_blank):
            in_footers = True
            collecting = match.group("token") in _BREAKING_TOKENS
            if collecting:
                found = True
                parts.append(match.group("value"))
        elif collecting:
            parts.append(text)
        after_blank = False
    return _one_line(" ".join(parts)) if found else None


def _parse_all(messages: Iterable[str]) -> list[ParsedCommit]:
    if isinstance(messages, (str, bytes)):
        raise TypeError("messages must be an iterable of commit messages, not a single string")
    return [parse_commit(message) for message in messages]


def _match_version(version: str) -> re.Match[str]:
    match = _SEMVER_RE.fullmatch(version) if isinstance(version, str) else None
    if match is None:
        raise ValueError(f"not a semantic version: {version!r}")
    return match


def _bump(base_version: str, commits: list[ParsedCommit]) -> str:
    match = _match_version(base_version)
    major, minor, patch = (int(match.group(part)) for part in ("major", "minor", "patch"))
    if not commits:
        return f"{major}.{minor}.{patch}"
    breaking = any(commit.breaking for commit in commits)
    if breaking and major > 0:
        return f"{major + 1}.0.0"
    if breaking or any(commit.type == "feat" for commit in commits):
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def _render(version: str, commits: list[ParsedCommit]) -> str:
    lines = [f"## {version}", ""]
    if not commits:
        lines.append("_No notable changes._")
    for title in _GROUP_TITLES:
        group = [commit for commit in commits if commit.group == title]
        if not group:
            continue
        lines += [f"### {title}", ""]
        for commit in group:
            scope = f"**{_one_line(commit.scope)}:** " if commit.scope else ""
            lines.append(f"- {scope}{_one_line(commit.subject)}")
            if commit.breaking_description:
                lines.append(f"  - {commit.breaking_description}")
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def _one_line(text: str) -> str:
    return " ".join(text.split())
