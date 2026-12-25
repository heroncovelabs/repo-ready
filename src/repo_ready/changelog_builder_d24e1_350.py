"""Conventional Commits parser and deterministic SemVer changelog builder.

``parse_commit`` turns one full commit message into a :class:`Commit`,
``next_version`` derives the next semantic version from a base version and a
commit list, ``render_release_notes`` renders grouped Markdown release notes,
and ``build_release`` does all three from raw messages.

Version rules (the highest applicable bump wins):

============================  ==========  ===============
Commits contain               ``>=1.0.0``  ``0.x``
============================  ==========  ===============
a breaking change             major       minor
a ``feat``                    minor       minor
anything else                 patch       patch
nothing                       unchanged   unchanged
============================  ==========  ===============

A ``0.x`` version is therefore never promoted to ``1.0.0`` automatically.
Non-conventional commits are kept: they count as "anything else" and are listed
under "Other Changes".
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "Commit",
    "Release",
    "build_release",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

# ``type(scope)!: subject`` per https://www.conventionalcommits.org/.
_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()]*)\))?"
    r"(?P<bang>!)?"
    r":[ \t]+(?P<subject>\S.*)$"
)
# Start of any footer: ``Token: value``, ``Token #value`` or a breaking footer.
_FOOTER_RE = re.compile(
    r"^(?:BREAKING[ -]CHANGE:(?:[ \t]|$)|[A-Za-z][A-Za-z0-9-]*(?::[ \t]| #))"
)
_BREAKING_RE = re.compile(r"^BREAKING[ -]CHANGE:(?:[ \t]+(?P<value>.*))?$")
_SEMVER_RE = re.compile(
    r"v?(?P<major>0|[1-9][0-9]*)\.(?P<minor>0|[1-9][0-9]*)\.(?P<patch>0|[1-9][0-9]*)"
    r"(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?"
)

# Display order of the release note groups.
_GROUP_TITLES = ("Breaking Changes", "Features", "Fixes", "Other Changes")


@dataclass(frozen=True)
class Commit:
    """One parsed commit message.

    ``type`` is lower-cased, and is ``None`` for a non-conventional commit, in
    which case ``subject`` is the whole first line.  ``scope`` is ``None`` when
    absent or blank.  ``breaking`` is true for a ``!`` header marker or a
    ``BREAKING CHANGE`` footer, and ``breaking_description`` holds the footer
    text (``None`` when there is none).
    """

    type: str | None
    subject: str
    scope: str | None = None
    breaking: bool = False
    breaking_description: str | None = None


@dataclass(frozen=True)
class Release:
    """The next version, its bump level and the Markdown release notes.

    ``bump`` is ``"major"``, ``"minor"``, ``"patch"`` or ``None`` (no commits)
    and names the version component that was actually incremented.
    """

    version: str
    bump: str | None
    notes: str


def parse_commit(message: str) -> Commit:
    """Parse one full commit ``message`` (header, body and footers).

    Footers start at the first footer-like line that follows a blank line.  A
    ``BREAKING CHANGE:`` or ``BREAKING-CHANGE:`` footer (upper case only) marks
    the commit as breaking, even if the header is not conventional.  Its value
    runs until the next footer.

    Raises ``TypeError`` if ``message`` is not a string and ``ValueError`` if it
    is blank.
    """
    if not isinstance(message, str):
        raise TypeError(f"commit message must be str, got {type(message).__name__}")
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message must not be blank")

    header = lines[0].strip()
    footer_values = _breaking_footers(lines[1:])
    description = "; ".join(value for value in footer_values if value) or None
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(
            type=None,
            subject=header,
            breaking=bool(footer_values),
            breaking_description=description,
        )
    return Commit(
        type=match.group("type").lower(),
        subject=match.group("subject").strip(),
        scope=(match.group("scope") or "").strip() or None,
        breaking=match.group("bang") is not None or bool(footer_values),
        breaking_description=description,
    )


def next_version(base_version: str, commits: Iterable[Commit]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version after ``base_version``.

    See the module docstring for the bump rules.  A leading ``v`` and any
    pre-release or build metadata are accepted but dropped from the result.

    Raises ``ValueError`` if ``base_version`` is not a semantic version and
    ``TypeError`` if an item is not a :class:`Commit`.
    """
    version, _ = _bump(base_version, _checked(commits))
    return version


def render_release_notes(version: str, commits: Iterable[Commit]) -> str:
    """Render Markdown release notes for ``version``.

    Each commit appears once, under Breaking Changes, Features, Fixes or Other
    Changes (in that order, empty groups omitted), keeping its input order
    within the group.

    Raises ``ValueError`` for a blank version and ``TypeError`` if an item is
    not a :class:`Commit`.
    """
    if not isinstance(version, str) or not version.strip():
        raise ValueError("version must be a non-empty string")

    grouped: dict[str, list[Commit]] = {title: [] for title in _GROUP_TITLES}
    for commit in _checked(commits):
        grouped[_group(commit)].append(commit)

    lines = [f"## {_one_line(version)}", ""]
    if not any(grouped.values()):
        lines.append("_No notable changes._")
    for title in _GROUP_TITLES:
        if grouped[title]:
            lines += [f"### {title}", ""]
            lines += [_render_commit(commit) for commit in grouped[title]]
            lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def build_release(base_version: str, messages: Iterable[str]) -> Release:
    """Parse ``messages`` and build the next :class:`Release` from them.

    Raises ``TypeError`` if ``messages`` is a single string or holds a
    non-string, and ``ValueError`` for a blank message or an invalid
    ``base_version``.
    """
    if isinstance(messages, str):
        raise TypeError("messages must be an iterable of strings, not a single str")
    commits = [parse_commit(message) for message in messages]
    version, bump = _bump(base_version, commits)
    return Release(version=version, bump=bump, notes=render_release_notes(version, commits))


def _breaking_footers(lines: list[str]) -> list[str]:
    """Return the text of each breaking footer in the lines after the header."""
    values: list[list[str]] = []
    current: list[str] | None = None
    in_footers = False
    previous_blank = False
    for line in lines:
        text = line.rstrip()
        is_footer = _FOOTER_RE.match(text) is not None
        in_footers = in_footers or (previous_blank and is_footer)
        previous_blank = not text
        if not in_footers:
            continue
        if is_footer:
            breaking = _BREAKING_RE.match(text)
            current = None
            if breaking is not None:
                current = [breaking.group("value") or ""]
                values.append(current)
        elif current is not None:
            current.append(text)
    return [_one_line(" ".join(parts)) for parts in values]


def _bump(base_version: str, commits: list[Commit]) -> tuple[str, str | None]:
    match = None
    if isinstance(base_version, str):
        match = _SEMVER_RE.fullmatch(base_version.strip())
    if match is None:
        raise ValueError(f"not a semantic version: {base_version!r}")
    major, minor, patch = (int(match.group(part)) for part in ("major", "minor", "patch"))

    breaking = any(commit.breaking for commit in commits)
    if breaking and major > 0:
        return f"{major + 1}.0.0", "major"
    if breaking or any(commit.type == "feat" for commit in commits):
        return f"{major}.{minor + 1}.0", "minor"
    if commits:
        return f"{major}.{minor}.{patch + 1}", "patch"
    return f"{major}.{minor}.{patch}", None


def _checked(commits: Iterable[Commit]) -> list[Commit]:
    checked = list(commits)
    for commit in checked:
        if not isinstance(commit, Commit):
            raise TypeError(f"expected Commit, got {type(commit).__name__}")
    return checked


def _group(commit: Commit) -> str:
    if commit.breaking:
        return "Breaking Changes"
    if commit.type == "feat":
        return "Features"
    if commit.type == "fix":
        return "Fixes"
    return "Other Changes"


def _render_commit(commit: Commit) -> str:
    text = _one_line(commit.subject)
    if commit.scope:
        text = f"**{_one_line(commit.scope)}:** {text}"
    if commit.breaking_description:
        text = f"{text} (BREAKING CHANGE: {_one_line(commit.breaking_description)})"
    return f"- {text}"


def _one_line(text: str) -> str:
    return " ".join(text.split())
