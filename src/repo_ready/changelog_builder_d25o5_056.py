"""Conventional Commits parser with a SemVer changelog and next-version builder.

``parse_commit`` turns a full commit message into a :class:`Commit`,
``next_version`` derives the next semantic version from a list of commits, and
``render_release_notes`` renders Markdown release notes grouped into Breaking
Changes, Features, Fixes, and Other Changes.

Version bump rules:

========================  ===========  ===========
Highest change            ``>= 1.0.0``  ``0.x``
========================  ===========  ===========
breaking                  major        minor
``feat``                  minor        minor
anything else             patch        patch
no commits                unchanged    unchanged
========================  ===========  ===========

A ``0.x`` version is never promoted to ``1.0.0`` automatically.
Non-conventional commits are kept: they are listed under Other Changes and
count as a patch change.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = ["Commit", "next_version", "parse_commit", "render_release_notes"]

# ``type(scope)!: subject`` per https://www.conventionalcommits.org/.
_HEADER_RE = re.compile(
    r"(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()]*)\))?"
    r"(?P<bang>!)?"
    r":[ \t]+(?P<subject>\S.*)"
)
# The first line of a footer: ``Token: value``, ``Token #value`` or a breaking footer.
_FOOTER_RE = re.compile(r"(?:BREAKING[ -]CHANGE:(?:[ \t]|$)|[A-Za-z][A-Za-z0-9-]*(?::[ \t]| #))")
_BREAKING_RE = re.compile(r"BREAKING[ -]CHANGE:(?:[ \t]+(?P<note>.*))?")
_SEMVER_RE = re.compile(
    r"v?(?P<major>0|[1-9][0-9]*)\.(?P<minor>0|[1-9][0-9]*)\.(?P<patch>0|[1-9][0-9]*)"
    r"(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?"
)

_BREAKING = "Breaking Changes"
_FEATURES = "Features"
_FIXES = "Fixes"
_OTHER = "Other Changes"
# Display order of the release note groups.
_GROUP_TITLES = (_BREAKING, _FEATURES, _FIXES, _OTHER)


@dataclass(frozen=True)
class Commit:
    """One parsed commit message.

    ``type`` is lower-cased and is ``None`` for a non-conventional commit, in
    which case ``subject`` is the whole first line.  ``scope`` is ``None`` when
    absent or blank.  ``breaking`` is true for a ``!`` marker or a
    ``BREAKING CHANGE`` footer, and ``breaking_notes`` holds the non-empty
    footer descriptions in message order.
    """

    type: str | None
    subject: str
    scope: str | None = None
    breaking: bool = False
    breaking_notes: tuple[str, ...] = ()


def parse_commit(message: str) -> Commit:
    """Parse a full commit ``message`` (header, body, and footers).

    Footers start at the first footer-like line that follows a blank line.
    ``BREAKING CHANGE:`` (or ``BREAKING-CHANGE:``) is only honoured there, and
    its description may continue over several lines up to the next footer.
    This applies to non-conventional commits too.

    Raises ``TypeError`` if ``message`` is not a string and ``ValueError`` if
    it is blank.
    """
    if not isinstance(message, str):
        raise TypeError(f"commit message must be a string, got {type(message).__name__}")
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message must not be blank")

    breaking_footer, notes = _breaking_footers(lines[1:])
    header = lines[0].strip()
    match = _HEADER_RE.fullmatch(header)
    if match is None:
        return Commit(None, header, breaking=breaking_footer, breaking_notes=notes)
    return Commit(
        type=match.group("type").lower(),
        subject=match.group("subject").strip(),
        scope=(match.group("scope") or "").strip() or None,
        breaking=breaking_footer or match.group("bang") is not None,
        breaking_notes=notes,
    )


def next_version(base_version: str, commits: Iterable[str | Commit]) -> str:
    """Return the ``MAJOR.MINOR.PATCH`` version that follows ``base_version``.

    ``commits`` holds raw messages and/or :class:`Commit` values.  The bump
    rules are listed in the module docstring.  A leading ``v`` and any
    pre-release or build metadata on ``base_version`` are accepted but dropped
    from the result.

    Raises ``ValueError`` for an invalid version or a blank message, and
    ``TypeError`` if ``commits`` is a single string or holds another type.
    """
    match = (
        _SEMVER_RE.fullmatch(base_version.strip()) if isinstance(base_version, str) else None
    )
    if match is None:
        raise ValueError(f"not a semantic version: {base_version!r}")
    major, minor, patch = (int(match.group(part)) for part in ("major", "minor", "patch"))

    groups = {_group(commit) for commit in _parsed(commits)}
    if _BREAKING in groups and major > 0:
        return f"{major + 1}.0.0"
    if _BREAKING in groups or _FEATURES in groups:
        return f"{major}.{minor + 1}.0"
    if groups:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def render_release_notes(version: str, commits: Iterable[str | Commit]) -> str:
    """Render Markdown release notes for ``version``.

    Groups appear as Breaking Changes, Features, Fixes (``fix`` and ``perf``),
    then Other Changes; empty groups are omitted and input order is kept within
    a group.  Each commit is listed once, with any breaking footer descriptions
    nested below it.

    Raises ``ValueError`` for a blank version or message, and ``TypeError`` if
    ``commits`` is a single string or holds another type.
    """
    if not isinstance(version, str) or not version.strip():
        raise ValueError("version must be a non-empty string")

    grouped: dict[str, list[Commit]] = {title: [] for title in _GROUP_TITLES}
    for commit in _parsed(commits):
        grouped[_group(commit)].append(commit)

    lines = [f"## {_one_line(version)}", ""]
    if not any(grouped.values()):
        lines.append("_No notable changes._")
    for title in _GROUP_TITLES:
        if not grouped[title]:
            continue
        lines += [f"### {title}", ""]
        for commit in grouped[title]:
            lines += _render_commit(commit)
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"


def _breaking_footers(lines: list[str]) -> tuple[bool, tuple[str, ...]]:
    """Scan the lines after the header for breaking-change footers."""
    in_footers = False
    previous_blank = False
    found = False
    notes: list[list[str]] = []
    current: list[str] | None = None
    for raw in lines:
        line = raw.rstrip()
        starts_footer = _FOOTER_RE.match(line) is not None
        in_footers = in_footers or (previous_blank and starts_footer)
        previous_blank = not line
        if not in_footers:
            continue
        if starts_footer:
            current = None
            breaking = _BREAKING_RE.fullmatch(line)
            if breaking is not None:
                found = True
                current = [breaking.group("note") or ""]
                notes.append(current)
        elif current is not None:
            current.append(line)
    joined = (_one_line(" ".join(parts)) for parts in notes)
    return found, tuple(note for note in joined if note)


def _parsed(commits: Iterable[str | Commit]) -> list[Commit]:
    if isinstance(commits, str):
        raise TypeError("commits must be an iterable of messages, not a single string")
    return [item if isinstance(item, Commit) else parse_commit(item) for item in commits]


def _group(commit: Commit) -> str:
    if commit.breaking:
        return _BREAKING
    if commit.type == "feat":
        return _FEATURES
    if commit.type in ("fix", "perf"):
        return _FIXES
    return _OTHER


def _render_commit(commit: Commit) -> list[str]:
    subject = _one_line(commit.subject)
    if commit.scope:
        subject = f"**{_one_line(commit.scope)}:** {subject}"
    return [f"- {subject}"] + [f"  - {_one_line(note)}" for note in commit.breaking_notes]


def _one_line(text: str) -> str:
    return " ".join(text.split())
