"""Conventional Commits parser and SemVer changelog / next-version builder.

``parse_commit`` turns one full commit message into a :class:`Commit`,
``next_version`` derives the next semantic version from a base version and a
list of commits, and ``render_release_notes`` renders grouped Markdown.
``build_release`` does all three from raw commit messages.

Version rules, applying the highest-ranking change in the list:

===========================  ==========  ==========
change                       1.0.0 on    0.x
===========================  ==========  ==========
breaking                     major       minor
``feat``                     minor       minor
anything else                patch       patch
no commits                   unchanged   unchanged
===========================  ==========  ==========

A 0.x version is never promoted to 1.0.0 automatically.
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
# The start of any footer: ``Token: value`` or ``Token #value``.
_FOOTER_RE = re.compile(r"^(?:BREAKING CHANGE|[A-Za-z][A-Za-z0-9-]*)(?::(?:[ \t]|$)| #)")
# The breaking-change token must be upper case.
_BREAKING_RE = re.compile(r"^BREAKING[ -]CHANGE:(?:[ \t]+|$)(?P<note>.*)$")

_NUMBER = r"(?:0|[1-9][0-9]*)"
_PRERELEASE_ID = rf"(?:{_NUMBER}|[0-9]*[A-Za-z-][0-9A-Za-z-]*)"
_SEMVER_RE = re.compile(
    rf"v?(?P<major>{_NUMBER})\.(?P<minor>{_NUMBER})\.(?P<patch>{_NUMBER})"
    rf"(?:-{_PRERELEASE_ID}(?:\.{_PRERELEASE_ID})*)?"
    r"(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?"
)

# Display order of the release note groups.
GROUP_TITLES = ("Breaking Changes", "Features", "Fixes", "Other Changes")


@dataclass(frozen=True)
class Commit:
    """One parsed commit message.

    ``type`` is lower-cased and is ``None`` for a non-conventional commit, in
    which case ``subject`` is the whole first line.  ``scope`` is ``None`` when
    absent or blank.  ``breaking`` is true for a ``!`` marker or a
    ``BREAKING CHANGE`` footer; ``breaking_notes`` holds the footer texts.
    """

    type: str | None
    subject: str
    scope: str | None = None
    breaking: bool = False
    breaking_notes: tuple[str, ...] = ()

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
    """The result of :func:`build_release`."""

    version: str
    notes: str
    commits: tuple[Commit, ...]


def parse_commit(message: str) -> Commit:
    """Parse one full commit ``message`` (header, body and footers).

    A header that is not ``type(scope)!: subject`` yields a non-conventional
    commit (``type is None``) rather than an error.  Footers are recognised
    only from the first footer line that follows a blank line.

    Raises ``TypeError`` if ``message`` is not a string and ``ValueError`` if
    it is blank.
    """
    if not isinstance(message, str):
        raise TypeError(f"expected str, got {type(message).__name__}")
    if not message.strip():
        raise ValueError("commit message must not be blank")

    lines = message.strip().splitlines()
    header = lines[0].strip()
    notes = _breaking_footers(lines[1:])
    match = _HEADER_RE.match(header)
    if match is None:
        commit_type, scope, subject, bang = None, None, header, False
    else:
        commit_type = match.group("type").lower()
        scope = (match.group("scope") or "").strip() or None
        subject = match.group("subject").strip()
        bang = match.group("bang") is not None
    return Commit(
        type=commit_type,
        subject=subject,
        scope=scope,
        breaking=bang or notes is not None,
        breaking_notes=tuple(note for note in notes or () if note),
    )


def next_version(base_version: str, commits: Iterable[Commit]) -> str:
    """Return the ``MAJOR.MINOR.PATCH`` version following ``base_version``.

    See the module docstring for the bump rules.  A leading ``v`` and any
    pre-release or build metadata are accepted but dropped from the result.

    Raises ``ValueError`` if ``base_version`` is not a semantic version and
    ``TypeError`` if an item is not a :class:`Commit`.
    """
    match = (
        _SEMVER_RE.fullmatch(base_version.strip()) if isinstance(base_version, str) else None
    )
    if match is None:
        raise ValueError(f"not a semantic version: {base_version!r}")
    major, minor, patch = (int(match.group(part)) for part in ("major", "minor", "patch"))

    groups = {commit.group for commit in _checked(commits)}
    if "Breaking Changes" in groups and major > 0:
        return f"{major + 1}.0.0"
    if "Breaking Changes" in groups or "Features" in groups:
        return f"{major}.{minor + 1}.0"
    if groups:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def render_release_notes(version: str, commits: Iterable[Commit]) -> str:
    """Render Markdown release notes for ``version``.

    Groups appear as Breaking Changes, Features, Fixes, then Other Changes
    (empty groups omitted); commits keep their input order within a group.
    Breaking-change footer texts are listed beneath their commit.

    Raises ``ValueError`` for a blank version and ``TypeError`` if an item is
    not a :class:`Commit`.
    """
    if not isinstance(version, str) or not version.strip():
        raise ValueError("version must be a non-empty string")

    grouped: dict[str, list[Commit]] = {title: [] for title in GROUP_TITLES}
    for commit in _checked(commits):
        grouped[commit.group].append(commit)

    lines = [f"## {_one_line(version)}", ""]
    if not any(grouped.values()):
        lines.append("_No notable changes._")
    for title in GROUP_TITLES:
        if not grouped[title]:
            continue
        lines += [f"### {title}", ""]
        for commit in grouped[title]:
            prefix = f"**{_one_line(commit.scope)}:** " if commit.scope else ""
            lines.append(f"- {prefix}{_one_line(commit.subject)}")
            lines += [f"  - {_one_line(note)}" for note in commit.breaking_notes]
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def build_release(base_version: str, messages: Iterable[str]) -> Release:
    """Parse ``messages`` and build the next version and its release notes.

    Raises ``TypeError`` if ``messages`` is a single string or holds a
    non-string, and ``ValueError`` for a blank message or an invalid
    ``base_version``.
    """
    if isinstance(messages, str):
        raise TypeError("messages must be an iterable of strings, not a string")
    commits = tuple(parse_commit(message) for message in messages)
    version = next_version(base_version, commits)
    return Release(version, render_release_notes(version, commits), commits)


def _breaking_footers(lines: list[str]) -> list[str] | None:
    """Return the breaking footer texts, or ``None`` if there is no such footer."""
    notes: list[list[str]] = []
    in_footers = False
    in_breaking = False
    after_blank = False
    for line in lines:
        starts_footer = _FOOTER_RE.match(line) is not None or _BREAKING_RE.match(line) is not None
        in_footers = in_footers or (after_blank and starts_footer)
        after_blank = not line.strip()
        if not in_footers:
            continue
        breaking = _BREAKING_RE.match(line)
        if breaking is not None:
            notes.append([breaking.group("note")])
            in_breaking = True
        elif starts_footer:
            in_breaking = False
        elif in_breaking:
            notes[-1].append(line)
    if not notes:
        return None
    return [_one_line(" ".join(parts)) for parts in notes]


def _checked(commits: Iterable[Commit]) -> list[Commit]:
    checked = list(commits)
    for commit in checked:
        if not isinstance(commit, Commit):
            raise TypeError(f"expected Commit, got {type(commit).__name__}")
    return checked


def _one_line(text: str) -> str:
    return " ".join(text.split())
