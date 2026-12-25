"""Conventional Commits parsing, SemVer bumping and release-note rendering.

``parse_commit`` turns a commit message into a :class:`Commit`.  Messages
that follow the `Conventional Commits <https://www.conventionalcommits.org/>`_
header form ``type(scope)!: subject`` are parsed into their parts; a
``BREAKING CHANGE:`` (or ``BREAKING-CHANGE:``) footer in the final paragraph
also marks the commit as breaking and supplies its description.  Any other
message is kept as a non-conventional commit whose subject is its first line.

``next_version`` computes the next ``MAJOR.MINOR.PATCH`` version:

- from ``1.0.0`` on, a breaking change bumps major, ``feat`` bumps minor and
  ``fix``/``perf`` bump patch;
- before ``1.0.0`` (``0.x``), a breaking change bumps minor and ``feat``,
  ``fix`` and ``perf`` bump patch;
- with no releasable commit the base version is returned unchanged.

``render_release_notes`` renders Markdown grouped, in order, into breaking
changes, features, fixes and other changes.  Entries within a group are
sorted by scope and subject, so the output does not depend on commit order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = ["Commit", "next_version", "parse_commit", "render_release_notes"]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*[^()\s][^()\r\n]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<note>.*)$")
_FOOTER_TOKEN_RE = re.compile(
    r"^(?:BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?:: | #)"
)
_PARAGRAPH_SPLIT_RE = re.compile(r"\n[ \t]*\n")
_VERSION_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_PATCH_TYPES = frozenset({"fix", "perf"})

_SECTIONS = (
    ("breaking", "BREAKING CHANGES"),
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class Commit:
    """A parsed commit message.

    ``type`` is ``None`` for messages that are not Conventional Commits.
    ``breaking_note`` holds the ``BREAKING CHANGE`` footer text, if any.
    """

    subject: str
    type: str | None = None
    scope: str | None = None
    breaking: bool = False
    breaking_note: str | None = None

    @property
    def is_conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> Commit:
    """Parse ``message`` into a :class:`Commit`.

    Raises :class:`ValueError` if the message is blank.
    """
    text = message.replace("\r\n", "\n").strip()
    if not text:
        raise ValueError("commit message is empty")

    header, _, body = text.partition("\n")
    header = header.strip()
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(subject=header)

    scope = match.group("scope")
    breaking_note = _breaking_footer(body)
    return Commit(
        subject=match.group("subject").strip(),
        type=match.group("type").lower(),
        scope=scope.strip() if scope is not None else None,
        breaking=match.group("bang") is not None or breaking_note is not None,
        breaking_note=breaking_note,
    )


def _breaking_footer(body: str) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text from the last paragraph."""
    paragraphs = _PARAGRAPH_SPLIT_RE.split(body.strip())
    lines = paragraphs[-1].splitlines()
    for index, line in enumerate(lines):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("note").strip()]
        for continuation in lines[index + 1 :]:
            if _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def _parse_version(version: str) -> tuple[int, int, int]:
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(f"invalid version {version!r}; expected MAJOR.MINOR.PATCH")
    major, minor, patch = (int(part) for part in match.groups())
    return major, minor, patch


def next_version(base: str, commits: Iterable[Commit]) -> str:
    """Return the version following ``base`` for the given ``commits``."""
    major, minor, patch = _parse_version(base)
    commits = list(commits)
    breaking = any(commit.breaking for commit in commits)
    feature = any(commit.type == "feat" for commit in commits)
    fix = any(commit.type in _PATCH_TYPES for commit in commits)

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


def _section_key(commit: Commit) -> str:
    if commit.breaking:
        return "breaking"
    if commit.type in ("feat", "fix"):
        return commit.type
    return "other"


def _entry(commit: Commit) -> str:
    text = commit.subject
    if commit.breaking and commit.breaking_note:
        text = commit.breaking_note
    if commit.scope:
        return f"- **{commit.scope}:** {text}"
    return f"- {text}"


def render_release_notes(version: str, commits: Iterable[Commit]) -> str:
    """Render Markdown release notes for ``version`` from ``commits``."""
    groups: dict[str, list[Commit]] = {key: [] for key, _ in _SECTIONS}
    for commit in commits:
        groups[_section_key(commit)].append(commit)

    lines = [f"## {version}"]
    for key, title in _SECTIONS:
        entries = sorted(
            groups[key], key=lambda c: ((c.scope or "").lower(), _entry(c))
        )
        if not entries:
            continue
        lines.extend(["", f"### {title}", ""])
        lines.extend(_entry(commit) for commit in entries)
    if len(lines) == 1:
        lines.extend(["", "_No changes._"])
    return "\n".join(lines) + "\n"
