"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` splits a commit message into its `Conventional Commits
<https://www.conventionalcommits.org/>`_ parts: ``type``, optional
``(scope)``, the ``!`` breaking marker, the subject, and any
``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footer.  Messages whose header
does not follow the convention are kept as non-conventional commits so they
can still be listed under "Other Changes".

``next_version`` derives the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commit messages:

- any breaking change bumps MAJOR, ``feat`` bumps MINOR, ``fix`` bumps PATCH;
  other types and non-conventional commits do not bump the version;
- before 1.0.0 the public API is not considered stable, so a breaking change
  bumps MINOR instead of MAJOR (``0.3.1`` -> ``0.4.0``).

``render_release_notes`` produces grouped Markdown ordered Breaking Changes,
Features, Bug Fixes, Other Changes.  Entries within a group are sorted by
their rendered text, so the output does not depend on input order.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "ConventionalCommit",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?"
    r":[ \t]+(?P<subject>\S.*?)[ \t]*$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE:[ \t]*(?P<text>.*)$")
_FOOTER_TOKEN_RE = re.compile(
    r"^(?:BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?::[ \t]| #)"
)
_VERSION_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_MAJOR, _MINOR, _PATCH = 3, 2, 1
_GROUPS = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` is ``None`` for non-conventional messages, in which case
    ``subject`` is the first line of the message and ``breaking`` is False.
    ``breaking_description`` holds the ``BREAKING CHANGE`` footer text, if any.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_description: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a single commit message into a :class:`ConventionalCommit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(type=None, scope=None, subject=header)

    scope = (match.group("scope") or "").strip() or None
    footer = _breaking_footer(lines[1:])
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope,
        subject=match.group("subject"),
        breaking=bool(match.group("bang")) or footer is not None,
        breaking_description=footer,
    )


def _breaking_footer(body_lines: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, joining continuation lines."""
    for index, line in enumerate(body_lines):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("text").strip()]
        for continuation in body_lines[index + 1 :]:
            if not continuation.strip() or _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def _parse_all(messages: Iterable[str]) -> list[ConventionalCommit]:
    return [parse_commit(message) for message in messages if message.strip()]


def _bump_level(commit: ConventionalCommit) -> int:
    if not commit.conventional:
        return 0
    if commit.breaking:
        return _MAJOR
    if commit.type == "feat":
        return _MINOR
    if commit.type == "fix":
        return _PATCH
    return 0


def next_version(base_version: str, messages: Iterable[str]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version after ``base_version``.

    A leading ``v`` on ``base_version`` is accepted; the result never has one.
    The base version is returned unchanged when no commit warrants a bump.
    """
    match = _VERSION_RE.match(base_version.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base_version!r}")
    major, minor, patch = (int(part) for part in match.groups())

    level = max((_bump_level(c) for c in _parse_all(messages)), default=0)
    if level == _MAJOR and major == 0:
        level = _MINOR

    if level == _MAJOR:
        return f"{major + 1}.0.0"
    if level == _MINOR:
        return f"{major}.{minor + 1}.0"
    if level == _PATCH:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _group_of(commit: ConventionalCommit) -> str:
    if commit.breaking:
        return "breaking"
    if commit.type in ("feat", "fix"):
        return commit.type
    return "other"


def _entry(commit: ConventionalCommit) -> str:
    text = commit.subject
    if commit.breaking and commit.breaking_description:
        text = commit.breaking_description
    if commit.scope:
        return f"- **{commit.scope}:** {text}"
    return f"- {text}"


def render_release_notes(version: str, messages: Iterable[str]) -> str:
    """Render grouped Markdown release notes for ``version``.

    Each commit appears in exactly one group; empty groups are omitted.
    """
    grouped: dict[str, list[ConventionalCommit]] = {key: [] for key, _ in _GROUPS}
    for commit in _parse_all(messages):
        grouped[_group_of(commit)].append(commit)

    lines = [f"## {version}"]
    for key, title in _GROUPS:
        entries = sorted(_entry(commit) for commit in grouped[key])
        if entries:
            lines.extend(["", f"### {title}", ""])
            lines.extend(entries)
    if len(lines) == 1:
        lines.extend(["", "_No changes._"])
    return "\n".join(lines) + "\n"
