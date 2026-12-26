"""Parse Conventional Commits and build SemVer release notes.

Pure standard library.  :func:`parse_commit` turns one commit message into a
:class:`ConventionalCommit`; messages whose header does not follow
``type(scope)!: subject`` are kept as non-conventional commits so they still
appear under "Other Changes".

:func:`next_version` bumps a ``MAJOR.MINOR.PATCH`` base version (an optional
leading ``v`` is preserved) from the most significant commit:

- a breaking change (``!`` or a ``BREAKING CHANGE:`` footer) bumps MAJOR,
- a ``feat`` bumps MINOR,
- a ``fix`` bumps PATCH,
- anything else leaves the version unchanged.

Before 1.0.0 the public API is unstable, so a breaking change only bumps MINOR
(``0.3.4`` -> ``0.4.0``) and never promotes the project to ``1.0.0``.

:func:`render_release_notes` groups commits into Breaking Changes, Features,
Bug Fixes and Other Changes, in that order, omitting empty sections.  Entries
inside a section are sorted, so the output depends only on the set of commits,
not on their order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "ConventionalCommit",
    "build_changelog",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<note>.*)$")
_FOOTER_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9-]*: |[A-Za-z][A-Za-z0-9-]* #|BREAKING CHANGE: )")
_VERSION_RE = re.compile(r"^(?P<prefix>v?)(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")

_SECTIONS: tuple[str, ...] = ("Breaking Changes", "Features", "Bug Fixes", "Other Changes")


@dataclass(frozen=True)
class ConventionalCommit:
    """One parsed commit; ``type`` is ``None`` for non-conventional messages."""

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_note: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None

    @property
    def header(self) -> str:
        """The commit header as written, normalised to lower-case type."""
        if self.type is None:
            return self.subject
        scope = f"({self.scope})" if self.scope else ""
        bang = "!" if self.breaking else ""
        return f"{self.type}{scope}{bang}: {self.subject}"


def _breaking_note(body_lines: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, joining continuation lines."""
    for index, line in enumerate(body_lines):
        match = _BREAKING_FOOTER_RE.match(line)
        if not match:
            continue
        parts = [match.group("note").strip()]
        for continuation in body_lines[index + 1 :]:
            if _FOOTER_RE.match(continuation):
                break
            if continuation.strip():
                parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def parse_commit(message: str) -> ConventionalCommit:
    """Parse one commit message into a :class:`ConventionalCommit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if not match:
        return ConventionalCommit(type=None, scope=None, subject=header)
    note = _breaking_note(lines[1:])
    scope = match.group("scope")
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or note is not None,
        breaking_note=note or None,
    )


def _bump_level(commits: Iterable[ConventionalCommit]) -> int:
    """Return 3 for major, 2 for minor, 1 for patch and 0 for no release."""
    level = 0
    for commit in commits:
        if commit.breaking:
            return 3
        if commit.type == "feat":
            level = max(level, 2)
        elif commit.type == "fix":
            level = max(level, 1)
    return level


def next_version(base_version: str, messages: Iterable[str]) -> str:
    """Return the version following ``base_version`` for the given commits."""
    match = _VERSION_RE.match(base_version.strip())
    if not match:
        raise ValueError(f"invalid base version: {base_version!r}")
    major, minor, patch = (int(match.group(name)) for name in ("major", "minor", "patch"))
    level = _bump_level(parse_commit(message) for message in messages)
    if major == 0 and level == 3:
        level = 2
    if level == 3:
        major, minor, patch = major + 1, 0, 0
    elif level == 2:
        minor, patch = minor + 1, 0
    elif level == 1:
        patch += 1
    return f"{match.group('prefix')}{major}.{minor}.{patch}"


def _section(commit: ConventionalCommit) -> str:
    if commit.breaking:
        return "Breaking Changes"
    if commit.type == "feat":
        return "Features"
    if commit.type == "fix":
        return "Bug Fixes"
    return "Other Changes"


def _entry(commit: ConventionalCommit, section: str) -> str:
    if section == "Other Changes":
        return f"- {commit.header}"
    scope = f"**{commit.scope}:** " if commit.scope else ""
    entry = f"- {scope}{commit.subject}"
    if commit.breaking_note:
        entry += f"\n  - {commit.breaking_note}"
    return entry


def render_release_notes(version: str, messages: Iterable[str], date: str | None = None) -> str:
    """Render grouped Markdown release notes for ``version``."""
    grouped: dict[str, list[str]] = {section: [] for section in _SECTIONS}
    for message in messages:
        commit = parse_commit(message)
        if not commit.subject:
            continue
        section = _section(commit)
        grouped[section].append(_entry(commit, section))

    title = f"## {version} ({date})" if date else f"## {version}"
    blocks = [title]
    for section in _SECTIONS:
        if grouped[section]:
            blocks.append(f"### {section}\n\n" + "\n".join(sorted(grouped[section])))
    if len(blocks) == 1:
        blocks.append("_No changes._")
    return "\n\n".join(blocks) + "\n"


def build_changelog(base_version: str, messages: Iterable[str], date: str | None = None) -> tuple[str, str]:
    """Return ``(next_version, release_notes)`` for commits since ``base_version``."""
    messages = list(messages)
    version = next_version(base_version, messages)
    return version, render_release_notes(version, messages, date)
