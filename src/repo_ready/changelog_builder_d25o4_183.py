"""Conventional Commits parsing and deterministic SemVer release notes.

``parse_commit`` splits a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ specification into its type,
optional scope, ``!`` breaking marker, subject and ``BREAKING CHANGE`` (or
``BREAKING-CHANGE``) footer.  Messages whose header does not match the
``type(scope)!: subject`` shape are kept as non-conventional commits.

``next_version`` derives the next semantic version from a base version and
a list of commit messages:

- from ``1.0.0`` on, a breaking change bumps MAJOR, a ``feat`` bumps MINOR
  and a ``fix`` bumps PATCH;
- before ``1.0.0`` (``0.y.z``) the public API is unstable, so a breaking
  change bumps MINOR and a ``feat`` or ``fix`` bumps PATCH;
- any other commits do not warrant a release and the base is returned.

``render_release_notes`` produces Markdown grouped into Breaking Changes,
Features, Bug Fixes and Other Changes, in that order.  Entries are sorted by
scope and text, so the output depends only on the set of commits and not on
the order they were supplied in.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "ConventionalCommit",
    "build_release",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()]*\S[^()]*)\))?"
    r"(?P<bang>!)?: +(?P<subject>\S.*?)\s*$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: *(?P<note>.*?)\s*$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?:: | #)")
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_SECTIONS = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` is ``None`` for messages that are not Conventional Commits; their
    ``subject`` is the first non-blank line of the message.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_note: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a single commit message.

    Raises :class:`ValueError` if the message is empty or blank.
    """
    lines = message.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    while lines and not lines[0].strip():
        lines.pop(0)
    if not lines:
        raise ValueError("commit message is empty")

    header, rest = lines[0].strip(), lines[1:]
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(type=None, scope=None, subject=header)

    scope = match.group("scope")
    note = _breaking_footer(rest)
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope is not None else None,
        subject=match.group("subject"),
        breaking=match.group("bang") is not None or note is not None,
        breaking_note=note or None,
    )


def _breaking_footer(lines: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, or ``None`` if absent.

    The footer value continues over following lines until a blank line or
    the next footer token.
    """
    for index, line in enumerate(lines):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("note")] if match.group("note") else []
        for continuation in lines[index + 1 :]:
            if not continuation.strip() or _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(parts)
    return None


def _parse_version(version: str) -> tuple[int, int, int]:
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(f"invalid base version: {version!r}")
    return int(match.group("major")), int(match.group("minor")), int(match.group("patch"))


def next_version(base_version: str, messages: Iterable[str]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version after ``base_version``.

    ``base_version`` may carry a leading ``v``; the result never does.
    """
    major, minor, patch = _parse_version(base_version)
    commits = [parse_commit(message) for message in messages]
    breaking = any(commit.breaking for commit in commits)
    feature = any(commit.type == "feat" for commit in commits)
    fix = any(commit.type == "fix" for commit in commits)

    if major == 0:
        if breaking:
            return f"0.{minor + 1}.0"
        if feature or fix:
            return f"0.{minor}.{patch + 1}"
    else:
        if breaking:
            return f"{major + 1}.0.0"
        if feature:
            return f"{major}.{minor + 1}.0"
        if fix:
            return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _section(commit: ConventionalCommit) -> str:
    if commit.breaking:
        return "breaking"
    if commit.type in ("feat", "fix"):
        return commit.type
    return "other"


def _entry(commit: ConventionalCommit, section: str) -> str:
    text = commit.subject
    if section == "breaking" and commit.breaking_note:
        text = commit.breaking_note
    elif section == "other" and commit.type is not None:
        text = f"{commit.type}: {text}"
    if commit.scope:
        return f"**{commit.scope}:** {text}"
    return text


def render_release_notes(
    version: str, messages: Iterable[str], date: str | None = None
) -> str:
    """Render grouped Markdown release notes for ``version``.

    Empty sections are omitted; with no commits at all a short placeholder
    line is emitted under the heading.
    """
    grouped: dict[str, list[tuple[str, str]]] = {key: [] for key, _ in _SECTIONS}
    for message in messages:
        commit = parse_commit(message)
        section = _section(commit)
        grouped[section].append((commit.scope or "", _entry(commit, section)))

    heading = f"## {version}" + (f" - {date}" if date else "")
    out = [heading, ""]
    for key, title in _SECTIONS:
        if not grouped[key]:
            continue
        out.extend([f"### {title}", ""])
        out.extend(f"- {entry}" for _, entry in sorted(grouped[key]))
        out.append("")
    if len(out) == 2:
        out.extend(["No changes.", ""])
    return "\n".join(out)


def build_release(
    base_version: str, messages: Iterable[str], date: str | None = None
) -> tuple[str, str]:
    """Return ``(next_version, release_notes)`` for ``messages``."""
    messages = list(messages)
    version = next_version(base_version, messages)
    return version, render_release_notes(version, messages, date)
