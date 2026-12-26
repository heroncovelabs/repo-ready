"""Conventional Commits parser with deterministic SemVer release notes.

``parse_commit`` splits a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ specification into its type,
optional scope, subject and breaking-change markers (a ``!`` before the
colon or a ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footer).  Messages
that do not follow the convention are kept as non-conventional commits so
they can still be reported.

``next_version`` derives the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits.  Only breaking changes, ``feat`` and ``fix``
carry SemVer meaning; while the major version is ``0`` every bump shifts one
level down (breaking -> minor, feat -> patch, fix -> patch), because the
public API is not yet considered stable.

``render_release_notes`` renders Markdown grouped into breaking changes,
features, bug fixes and other changes, always in that order.  Entries within
a group are sorted by scope and subject, so the output does not depend on
the order of the input commits.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = ["Commit", "next_version", "parse_commit", "render_release_notes"]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_FOOTER_TOKEN_RE = re.compile(r"^(?:BREAKING[ -]CHANGE|[A-Za-z-]+)(?:: | #)")
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: (?P<text>.*)$")
_VERSION_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_MAJOR, _MINOR, _PATCH = 3, 2, 1


@dataclass(frozen=True)
class Commit:
    """A parsed commit message.

    For non-conventional messages ``type`` is ``None``, ``conventional`` is
    ``False`` and ``subject`` holds the first line of the message.
    """

    subject: str
    type: str | None = None
    scope: str | None = None
    breaking: bool = False
    breaking_description: str | None = None
    conventional: bool = False


def parse_commit(message: str) -> Commit:
    """Parse one commit message into a :class:`Commit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(subject=header)

    breaking_description = _breaking_footer(lines[1:])
    return Commit(
        subject=match["subject"].strip(),
        type=match["type"].lower(),
        scope=match["scope"].strip() if match["scope"] else None,
        breaking=bool(match["bang"]) or breaking_description is not None,
        breaking_description=breaking_description,
        conventional=True,
    )


def _breaking_footer(lines: list[str]) -> str | None:
    """Return the text of a ``BREAKING CHANGE`` footer, if present.

    The footer value continues over following lines until a blank line or
    the next footer token.
    """
    for index, line in enumerate(lines):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match["text"].strip()]
        for continuation in lines[index + 1 :]:
            if not continuation.strip() or _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def _as_commits(commits: Iterable[Commit | str]) -> list[Commit]:
    return [c if isinstance(c, Commit) else parse_commit(c) for c in commits]


def _bump_level(commit: Commit) -> int:
    if commit.breaking:
        return _MAJOR
    if commit.type == "feat":
        return _MINOR
    if commit.type == "fix":
        return _PATCH
    return 0


def next_version(base_version: str, commits: Iterable[Commit | str]) -> str:
    """Return the version that follows ``base_version`` given ``commits``.

    ``commits`` may mix :class:`Commit` objects and raw messages.  When no
    commit warrants a release the base version is returned unchanged.
    """
    match = _VERSION_RE.match(base_version.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base_version!r}")
    major, minor, patch = (int(part) for part in match.groups())

    level = max((_bump_level(c) for c in _as_commits(commits)), default=0)
    if major == 0 and level:
        level = max(level - 1, _PATCH)

    if level == _MAJOR:
        return f"{major + 1}.0.0"
    if level == _MINOR:
        return f"{major}.{minor + 1}.0"
    if level == _PATCH:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _entry(commit: Commit, text: str) -> str:
    if commit.scope:
        return f"- **{commit.scope}:** {text}"
    return f"- {text}"


def _sort_key(commit: Commit) -> tuple[str, str, str]:
    return (commit.scope or "", commit.subject, commit.breaking_description or "")


def render_release_notes(
    version: str, commits: Iterable[Commit | str], date: str | None = None
) -> str:
    """Render grouped Markdown release notes for ``version``.

    Breaking commits are listed only under "Breaking Changes", using the
    footer description when one is given.  Empty groups are omitted.
    """
    groups: dict[str, list[str]] = {
        "Breaking Changes": [],
        "Features": [],
        "Bug Fixes": [],
        "Other Changes": [],
    }
    for commit in sorted(_as_commits(commits), key=_sort_key):
        if not commit.subject:
            continue
        if commit.breaking:
            text = commit.breaking_description or commit.subject
            groups["Breaking Changes"].append(_entry(commit, text))
        elif commit.type == "feat":
            groups["Features"].append(_entry(commit, commit.subject))
        elif commit.type == "fix":
            groups["Bug Fixes"].append(_entry(commit, commit.subject))
        else:
            groups["Other Changes"].append(_entry(commit, commit.subject))

    heading = f"## {version} - {date}" if date else f"## {version}"
    out = [heading]
    for title, entries in groups.items():
        if entries:
            out += ["", f"### {title}", "", *entries]
    if len(out) == 1:
        out += ["", "No notable changes."]
    return "\n".join(out) + "\n"
