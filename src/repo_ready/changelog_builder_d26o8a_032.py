"""Conventional Commits parser and deterministic SemVer release builder.

``parse_commit`` turns a commit message into a :class:`Commit`, recognizing the
`Conventional Commits <https://www.conventionalcommits.org/>`_ header
``type(scope)!: subject`` and ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:``
footers.  Messages that do not follow the convention are still returned, with
``conventional`` set to ``False``, so they can be listed as other changes.

``next_version`` computes the next semantic version from a base version and a
list of commits:

- any breaking change bumps the major version, any ``feat`` the minor version
  and any ``fix`` the patch version; other commits do not trigger a release;
- before 1.0.0 the public API is not considered stable, so a breaking change
  bumps the minor version instead of the major one (``0.3.1`` -> ``0.4.0``).

``render_release_notes`` produces Markdown grouped into breaking changes,
features, bug fixes and other changes, always in that order.  Entries inside a
group are sorted, so the output does not depend on the order of the commits.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "Commit",
    "Release",
    "bump_level",
    "build_release",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<breaking>!)?: (?P<subject>.*\S)\s*$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<text>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:[A-Za-z-]+|BREAKING CHANGE)(?:: | #)")
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_LEVELS = ("patch", "minor", "major")
_SECTIONS = ("Breaking Changes", "Features", "Bug Fixes", "Other Changes")


@dataclass(frozen=True)
class Commit:
    """A parsed commit message.

    For a non-conventional message ``type`` and ``scope`` are ``None`` and
    ``subject`` is the first line of the message.
    """

    subject: str
    type: str | None = None
    scope: str | None = None
    breaking: bool = False
    breaking_description: str | None = None
    body: str = ""

    @property
    def conventional(self) -> bool:
        return self.type is not None

    @property
    def header(self) -> str:
        """The commit header in its canonical ``type(scope)!: subject`` form."""
        if not self.conventional:
            return self.subject
        scope = f"({self.scope})" if self.scope else ""
        bang = "!" if self.breaking else ""
        return f"{self.type}{scope}{bang}: {self.subject}"


@dataclass(frozen=True)
class Release:
    """The outcome of :func:`build_release`."""

    version: str
    bump: str | None
    notes: str


def parse_commit(message: str) -> Commit:
    """Parse ``message`` as a Conventional Commit."""
    lines = message.strip().splitlines()
    first = lines[0].strip() if lines else ""
    body = "\n".join(lines[1:]).strip()
    match = _HEADER_RE.match(first)
    if match is None:
        return Commit(subject=first, body=body)

    description = _breaking_footer(lines[1:])
    return Commit(
        subject=match["subject"].strip(),
        type=match["type"].lower(),
        scope=(match["scope"] or "").strip() or None,
        breaking=bool(match["breaking"]) or description is not None,
        breaking_description=description,
        body=body,
    )


def _breaking_footer(lines: list[str]) -> str | None:
    """Return the text of the first breaking-change footer, if any.

    The footer value continues over following lines until a blank line or the
    next footer token.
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


def _as_commits(commits: Iterable[str | Commit]) -> list[Commit]:
    return [c if isinstance(c, Commit) else parse_commit(c) for c in commits]


def bump_level(commits: Iterable[str | Commit]) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` (no release)."""
    level = -1
    for commit in _as_commits(commits):
        if commit.breaking:
            level = max(level, 2)
        elif commit.type == "feat":
            level = max(level, 1)
        elif commit.type == "fix":
            level = max(level, 0)
    return _LEVELS[level] if level >= 0 else None


def next_version(base_version: str, commits: Iterable[str | Commit]) -> str:
    """Return the version following ``base_version`` for ``commits``.

    ``base_version`` must be ``MAJOR.MINOR.PATCH`` with an optional ``v``
    prefix; the result never carries the prefix.  When no commit triggers a
    release the base version is returned unchanged.
    """
    match = _VERSION_RE.match(base_version.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base_version!r}")
    major, minor, patch = (int(match[key]) for key in ("major", "minor", "patch"))

    level = bump_level(commits)
    if level == "major" and major == 0:
        level = "minor"
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _entry(commit: Commit, section: str) -> str:
    if section == "Other Changes":
        return commit.header
    text = f"**{commit.scope}:** {commit.subject}" if commit.scope else commit.subject
    if section == "Breaking Changes" and commit.breaking_description:
        text += f" — {commit.breaking_description}"
    return text


def _section(commit: Commit) -> str:
    if commit.breaking:
        return "Breaking Changes"
    if commit.type == "feat":
        return "Features"
    if commit.type == "fix":
        return "Bug Fixes"
    return "Other Changes"


def render_release_notes(
    version: str, commits: Iterable[str | Commit], date: str | None = None
) -> str:
    """Render grouped Markdown release notes for ``version``.

    Each commit is listed once, in the first matching group.  Commits with an
    empty subject are skipped and empty groups are omitted.
    """
    groups: dict[str, list[str]] = {name: [] for name in _SECTIONS}
    for commit in _as_commits(commits):
        if commit.subject:
            section = _section(commit)
            groups[section].append(_entry(commit, section))

    heading = f"## {version}" + (f" - {date}" if date else "")
    blocks = [heading]
    for name in _SECTIONS:
        if groups[name]:
            items = "\n".join(f"- {entry}" for entry in sorted(groups[name]))
            blocks.append(f"### {name}\n\n{items}")
    if len(blocks) == 1:
        blocks.append("No notable changes.")
    return "\n\n".join(blocks) + "\n"


def build_release(
    base_version: str, messages: Iterable[str | Commit], date: str | None = None
) -> Release:
    """Compute the next version and its release notes in one step."""
    commits = _as_commits(messages)
    version = next_version(base_version, commits)
    notes = render_release_notes(version, commits, date)
    return Release(version=version, bump=bump_level(commits), notes=notes)
