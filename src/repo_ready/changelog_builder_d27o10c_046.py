"""Conventional Commits parser with a deterministic SemVer release builder.

``parse_commit`` turns a commit message into a :class:`Commit` following the
`Conventional Commits <https://www.conventionalcommits.org/>`_ header
grammar ``type(scope)!: subject``.  A change is breaking when the header
carries ``!`` or the body has a ``BREAKING CHANGE:`` (or
``BREAKING-CHANGE:``) footer.  Messages that do not match the grammar are
kept as non-conventional commits so they still show up in release notes.

``next_version`` computes the next ``MAJOR.MINOR.PATCH`` version:

- from ``1.0.0`` on, a breaking change bumps major, ``feat`` bumps minor and
  ``fix`` bumps patch;
- before ``1.0.0`` (``0.y.z``) the public API is unstable, so a breaking
  change bumps minor and ``feat``/``fix`` bump patch;
- with no breaking change, ``feat`` or ``fix`` the base version is returned
  unchanged (nothing to release).

``render_release_notes`` renders Markdown grouped, in this order, into
breaking changes, features, bug fixes and other changes.  Each commit lands
in exactly one group, empty groups are omitted and commits keep their input
order within a group, so the same input always yields the same output.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = ["Commit", "next_version", "parse_commit", "render_release_notes"]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?: (?P<subject>.*\S)\s*$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<text>.*)$")
_FOOTER_TOKEN_RE = re.compile(
    r"^(?:BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?:: | #)"
)
_VERSION_RE = re.compile(
    r"^(?P<prefix>v?)(?P<major>0|[1-9]\d*)\."
    r"(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_SECTIONS = (
    ("breaking", "⚠ BREAKING CHANGES"),
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class Commit:
    """A parsed commit message.

    ``type`` is ``None`` for non-conventional messages, whose ``subject`` is
    the first line of the message.  ``breaking_description`` holds the text
    of a ``BREAKING CHANGE`` footer, if any.
    """

    subject: str
    type: str | None = None
    scope: str | None = None
    breaking: bool = False
    breaking_description: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> Commit:
    """Parse ``message`` into a :class:`Commit`.

    Raises :class:`ValueError` for an empty or whitespace-only message.
    """
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message is empty")
    header = lines[0].strip()
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(subject=header)

    scope = (match.group("scope") or "").strip() or None
    description = _breaking_footer(lines[1:])
    return Commit(
        subject=match.group("subject").strip(),
        type=match.group("type").lower(),
        scope=scope,
        breaking=bool(match.group("bang")) or description is not None,
        breaking_description=description or None,
    )


def _breaking_footer(body: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, or ``None`` if absent.

    The footer value continues over following lines until a blank line or
    the next footer token.  An empty value yields ``""``.
    """
    for index, line in enumerate(body):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("text").strip()]
        for continuation in body[index + 1 :]:
            if not continuation.strip() or _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def _as_commits(commits: Iterable[str | Commit]) -> list[Commit]:
    return [c if isinstance(c, Commit) else parse_commit(c) for c in commits]


def next_version(base: str, commits: Iterable[str | Commit]) -> str:
    """Return the version following ``base`` given ``commits``.

    ``base`` must be ``MAJOR.MINOR.PATCH`` with an optional ``v`` prefix,
    which is preserved.  Raises :class:`ValueError` for any other format.
    """
    match = _VERSION_RE.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    prefix = match.group("prefix")
    major, minor, patch = (int(match.group(k)) for k in ("major", "minor", "patch"))

    parsed = _as_commits(commits)
    breaking = any(c.breaking for c in parsed)
    feature = any(c.type == "feat" for c in parsed)
    fix = any(c.type == "fix" for c in parsed)

    if major == 0:
        if breaking:
            minor, patch = minor + 1, 0
        elif feature or fix:
            patch += 1
    elif breaking:
        major, minor, patch = major + 1, 0, 0
    elif feature:
        minor, patch = minor + 1, 0
    elif fix:
        patch += 1
    return f"{prefix}{major}.{minor}.{patch}"


def _section_of(commit: Commit) -> str:
    if commit.breaking:
        return "breaking"
    if commit.type in ("feat", "fix"):
        return commit.type
    return "other"


def _entry(commit: Commit, section: str) -> list[str]:
    text = commit.subject
    if commit.scope:
        text = f"**{commit.scope}:** {text}"
    if section == "other" and commit.type is not None:
        text = f"{text} ({commit.type})"
    lines = [f"- {text}"]
    if section == "breaking" and commit.breaking_description:
        lines.append(f"  - {commit.breaking_description}")
    return lines


def render_release_notes(version: str, commits: Iterable[str | Commit]) -> str:
    """Render grouped Markdown release notes for ``version``."""
    groups: dict[str, list[Commit]] = {key: [] for key, _ in _SECTIONS}
    for commit in _as_commits(commits):
        groups[_section_of(commit)].append(commit)

    lines = [f"## {version}"]
    for key, title in _SECTIONS:
        if not groups[key]:
            continue
        lines += ["", f"### {title}", ""]
        for commit in groups[key]:
            lines += _entry(commit, key)
    if len(lines) == 1:
        lines += ["", "No changes."]
    return "\n".join(lines) + "\n"
