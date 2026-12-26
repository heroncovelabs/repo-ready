"""Conventional Commits parser and deterministic SemVer changelog builder.

``parse_commit`` splits a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ specification into its type,
optional scope, subject and breaking-change information (either the ``!``
marker before the colon or a ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:``
footer).  Messages whose header does not follow the convention are kept as
non-conventional commits rather than rejected.

``next_version`` derives the next semantic version from a base version and
a list of commits:

- ``>= 1.0.0``: breaking change -> major, ``feat`` -> minor, ``fix`` -> patch;
- ``0.y.z`` (pre-1.0): every bump shifts down one level, so a breaking change
  bumps the minor and ``feat``/``fix`` bump the patch;
- commits that warrant no release (``docs``, ``chore``, non-conventional
  messages, ...) leave the version unchanged.

``render_release_notes`` produces Markdown grouped into Breaking Changes,
Features, Bug Fixes and Other Changes (in that order, empty groups omitted).
Each commit appears in exactly one group and commits keep their input order
within a group, so the same input always yields the same output.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "Commit",
    "bump_level",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*[^()\s][^()\r\n]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<note>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9-]*|BREAKING CHANGE)(?:: | #)")
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_BUMP_ORDER = ("patch", "minor", "major")
_SECTIONS = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class Commit:
    """A parsed commit message.

    ``type`` and ``scope`` are ``None`` for non-conventional commits, whose
    ``subject`` is the raw first line.  ``breaking_note`` holds the text of a
    ``BREAKING CHANGE`` footer when one is present.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_note: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> Commit:
    """Parse a commit message into a :class:`Commit`.

    Raises :class:`ValueError` if the message has no non-blank header line.
    """
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message is empty")
    header = lines[0].strip()
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(type=None, scope=None, subject=header)

    scope = match.group("scope")
    note = _breaking_footer(lines[1:])
    return Commit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope is not None else None,
        subject=match.group("subject").strip(),
        breaking=match.group("bang") is not None or note is not None,
        breaking_note=note or None,
    )


def _breaking_footer(lines: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, or ``None`` if absent.

    The footer value continues over following lines until a blank line or
    the next footer token.  An empty value is returned as ``""``.
    """
    for index, line in enumerate(lines):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("note").strip()]
        for continuation in lines[index + 1 :]:
            if not continuation.strip() or _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def _as_commits(commits: Iterable[str | Commit]) -> list[Commit]:
    return [c if isinstance(c, Commit) else parse_commit(c) for c in commits]


def bump_level(commits: Iterable[str | Commit]) -> str | None:
    """Return the SemVer level (``major``/``minor``/``patch``) the commits
    warrant under post-1.0 rules, or ``None`` if none warrants a release."""
    level = -1
    for commit in _as_commits(commits):
        if commit.breaking:
            return "major"
        if commit.type == "feat":
            level = max(level, _BUMP_ORDER.index("minor"))
        elif commit.type == "fix":
            level = max(level, _BUMP_ORDER.index("patch"))
    return _BUMP_ORDER[level] if level >= 0 else None


def next_version(base: str, commits: Iterable[str | Commit]) -> str:
    """Compute the next version after ``base`` (``MAJOR.MINOR.PATCH``, an
    optional leading ``v`` is accepted and dropped) for ``commits``."""
    match = _VERSION_RE.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(match.group(k)) for k in ("major", "minor", "patch"))

    level = bump_level(commits)
    if major == 0 and level is not None:
        level = "minor" if level == "major" else "patch"

    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _section_of(commit: Commit) -> str:
    if commit.breaking:
        return "breaking"
    if commit.type in ("feat", "fix"):
        return commit.type
    return "other"


def _format_entry(commit: Commit, section: str) -> str:
    text = commit.subject
    if commit.scope:
        text = f"**{commit.scope}:** {text}"
    if section == "other" and commit.conventional:
        text = f"{commit.type}: {text}"
    entry = f"- {text}"
    if section == "breaking" and commit.breaking_note:
        entry += f"\n  - {commit.breaking_note}"
    return entry


def render_release_notes(
    version: str, commits: Iterable[str | Commit], date: str | None = None
) -> str:
    """Render grouped Markdown release notes for ``version``."""
    grouped: dict[str, list[str]] = {key: [] for key, _ in _SECTIONS}
    for commit in _as_commits(commits):
        section = _section_of(commit)
        grouped[section].append(_format_entry(commit, section))

    heading = f"## {version}" + (f" - {date}" if date else "")
    blocks = [heading]
    for key, title in _SECTIONS:
        if grouped[key]:
            blocks.append(f"### {title}\n\n" + "\n".join(grouped[key]))
    if len(blocks) == 1:
        blocks.append("_No changes._")
    return "\n\n".join(blocks) + "\n"
