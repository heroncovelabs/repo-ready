"""Conventional Commits parser and deterministic SemVer changelog builder.

``parse_commit`` turns a full commit message into a :class:`ParsedCommit`,
``next_version`` computes the following semantic version, and
``render_release_notes`` renders grouped Markdown.  ``build_changelog`` does
all three from a base version and raw commit messages.

Version rules, applying the highest one that matches any commit:

==================  ==========  =========
Commits contain     ``>=1.0.0``  ``0.x``
==================  ==========  =========
a breaking change   major       minor
a ``feat``          minor       minor
anything else       patch       patch
==================  ==========  =========

With no commits the version is not bumped.  A ``0.x`` version is never promoted
to ``1.0.0`` automatically.

Messages that do not follow Conventional Commits are kept, not dropped: they
have no type, use their first line as the subject, and count as other changes.
A ``BREAKING CHANGE`` footer marks any commit as breaking.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "ParsedCommit",
    "Release",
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
    r"(?::(?:[ \t]+|$)| #)"
    r"(?P<value>.*)$"
)
_BREAKING_TOKENS = frozenset({"BREAKING CHANGE", "BREAKING-CHANGE"})
_NUMBER = r"(?:0|[1-9][0-9]*)"
_PRERELEASE_ID = rf"(?:{_NUMBER}|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_SEMVER_RE = re.compile(
    rf"v?(?P<major>{_NUMBER})\.(?P<minor>{_NUMBER})\.(?P<patch>{_NUMBER})"
    rf"(?:-{_PRERELEASE_ID}(?:\.{_PRERELEASE_ID})*)?"
    r"(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?"
)

# Display order of the release note groups.
_GROUP_TITLES = ("Breaking Changes", "Features", "Fixes", "Other Changes")


@dataclass(frozen=True)
class ParsedCommit:
    """One parsed commit message.

    ``type`` is lower-cased and ``None`` for a non-conventional message.
    ``scope`` is ``None`` when absent or blank.  ``breaking_notes`` holds the
    text of each ``BREAKING CHANGE`` footer, in message order.
    """

    type: str | None
    subject: str
    scope: str | None = None
    breaking: bool = False
    breaking_notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class Release:
    """The next version, the bump applied to reach it, and its release notes.

    ``bump`` is ``"major"``, ``"minor"``, ``"patch"`` or ``"none"``.
    """

    version: str
    bump: str
    notes: str


def parse_commit(message: str) -> ParsedCommit:
    """Parse a full commit ``message`` (header, body and footers).

    Footers follow a blank line.  Both ``BREAKING CHANGE`` and
    ``BREAKING-CHANGE`` are recognised, in upper case only, and their text may
    continue over following lines up to the next footer or blank line.

    Raises ``TypeError`` if ``message`` is not a string and ``ValueError`` if
    it is blank.
    """
    if not isinstance(message, str):
        raise TypeError(f"commit message must be a string, got {type(message).__name__}")
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message must not be blank")

    header = lines[0].strip()
    notes = _breaking_notes(lines[1:])
    match = _HEADER_RE.match(header)
    if match is None:
        return ParsedCommit(None, header, breaking=bool(notes), breaking_notes=notes)
    return ParsedCommit(
        type=match.group("type").lower(),
        subject=match.group("subject").strip(),
        scope=(match.group("scope") or "").strip() or None,
        breaking=match.group("bang") is not None or bool(notes),
        breaking_notes=notes,
    )


def next_version(base_version: str, commits: Iterable[ParsedCommit]) -> str:
    """Return the ``MAJOR.MINOR.PATCH`` version following ``base_version``.

    See the module docstring for the bump rules.  A leading ``v``, surrounding
    whitespace, pre-release and build metadata are accepted on
    ``base_version`` but dropped from the result.

    Raises ``ValueError`` if ``base_version`` is not a semantic version and
    ``TypeError`` if a commit is not a :class:`ParsedCommit`.
    """
    major, minor, patch = _parse_version(base_version)
    bump = _bump_for(major, _checked(commits))
    if bump == "major":
        return f"{major + 1}.0.0"
    if bump == "minor":
        return f"{major}.{minor + 1}.0"
    if bump == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def render_release_notes(version: str, commits: Iterable[ParsedCommit]) -> str:
    """Render Markdown release notes for ``version``.

    Groups appear as Breaking Changes, Features, Fixes, then Other Changes,
    with empty groups omitted.  Each commit is listed once and keeps its input
    order within a group.  Breaking change footers are nested under their
    commit.

    Raises ``ValueError`` for a blank version and ``TypeError`` if a commit is
    not a :class:`ParsedCommit`.
    """
    if not isinstance(version, str) or not version.strip():
        raise ValueError("version must be a non-empty string")

    grouped: dict[str, list[ParsedCommit]] = {title: [] for title in _GROUP_TITLES}
    for commit in _checked(commits):
        grouped[_group(commit)].append(commit)

    lines = [f"## {_one_line(version)}", ""]
    if not any(grouped.values()):
        lines.append("_No changes._")
    for title in _GROUP_TITLES:
        if not grouped[title]:
            continue
        lines += [f"### {title}", ""]
        for commit in grouped[title]:
            lines += _render_commit(commit)
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def build_changelog(base_version: str, messages: Iterable[str]) -> Release:
    """Parse ``messages`` and build the release following ``base_version``.

    Raises ``TypeError`` if ``messages`` is a single string or holds a
    non-string, and ``ValueError`` for a blank message or an invalid version.
    """
    if isinstance(messages, str):
        raise TypeError("messages must be an iterable of strings, not a single string")
    commits = [parse_commit(message) for message in messages]
    major = _parse_version(base_version)[0]
    version = next_version(base_version, commits)
    return Release(
        version=version,
        bump=_bump_for(major, commits),
        notes=render_release_notes(version, commits),
    )


def _breaking_notes(lines: list[str]) -> tuple[str, ...]:
    notes: list[list[str]] = []
    current: list[str] | None = None
    in_footers = False
    after_blank = False
    for line in lines:
        if not line.strip():
            current = None
            after_blank = True
            continue
        match = _FOOTER_RE.match(line)
        if match is not None and (in_footers or after_blank):
            in_footers = True
            current = None
            if match.group("token") in _BREAKING_TOKENS:
                current = [match.group("value")]
                notes.append(current)
        elif current is not None:
            current.append(line)
        after_blank = False
    return tuple(_one_line(" ".join(note)) for note in notes)


def _parse_version(version: str) -> tuple[int, int, int]:
    match = _SEMVER_RE.fullmatch(version.strip()) if isinstance(version, str) else None
    if match is None:
        raise ValueError(f"not a semantic version: {version!r}")
    return int(match.group("major")), int(match.group("minor")), int(match.group("patch"))


def _bump_for(major: int, commits: list[ParsedCommit]) -> str:
    if not commits:
        return "none"
    if any(commit.breaking for commit in commits):
        return "major" if major > 0 else "minor"
    if any(commit.type == "feat" for commit in commits):
        return "minor"
    return "patch"


def _checked(commits: Iterable[ParsedCommit]) -> list[ParsedCommit]:
    checked = list(commits)
    for commit in checked:
        if not isinstance(commit, ParsedCommit):
            raise TypeError(f"expected ParsedCommit, got {type(commit).__name__}")
    return checked


def _group(commit: ParsedCommit) -> str:
    if commit.breaking:
        return "Breaking Changes"
    if commit.type == "feat":
        return "Features"
    if commit.type == "fix":
        return "Fixes"
    return "Other Changes"


def _render_commit(commit: ParsedCommit) -> list[str]:
    subject = _one_line(commit.subject)
    if commit.scope:
        subject = f"**{_one_line(commit.scope)}:** {subject}"
    notes = [f"  - {_one_line(note)}" for note in commit.breaking_notes if note.strip()]
    return [f"- {subject}", *notes]


def _one_line(text: str) -> str:
    return " ".join(text.split())
