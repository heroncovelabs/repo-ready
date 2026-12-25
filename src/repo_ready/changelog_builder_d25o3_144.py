"""Conventional Commits parsing and deterministic SemVer release notes.

``parse_commit`` splits a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ convention into its type, optional
scope, breaking marker (``!`` in the header or a ``BREAKING CHANGE:`` /
``BREAKING-CHANGE:`` footer) and subject.  Messages whose header does not
match the convention are kept as non-conventional commits so they can still
be listed.

``next_version`` computes the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits:

- from ``1.0.0`` on, a breaking change bumps major, a ``feat`` bumps minor
  and a ``fix`` bumps patch;
- before ``1.0.0`` (``0.x.y``) the public API is unstable, so a breaking
  change bumps minor and a ``feat`` or ``fix`` bumps patch;
- other commits do not trigger a release and leave the version unchanged.

``render_release_notes`` renders grouped Markdown: breaking changes,
features, bug fixes and other changes, in that order.  Entries within a group
are sorted by scope and subject, so the output does not depend on the order
of the input commits.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

__all__ = ["Commit", "next_version", "parse_commit", "render_release_notes"]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()]*)\))?"
    r"(?P<bang>!)?: (?P<subject>.*\S)\s*$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<note>.*)$")
_FOOTER_RE = re.compile(r"^(?:BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?:: | #)")
_VERSION_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_SECTIONS = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class Commit:
    """A parsed commit message.

    ``type`` is lower-cased and empty for non-conventional commits, whose
    ``subject`` is the first line of the message.  ``breaking_note`` holds the
    text of a ``BREAKING CHANGE`` footer, if any.
    """

    type: str
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_note: str | None = None

    @property
    def conventional(self) -> bool:
        return bool(self.type)


def parse_commit(message: str) -> Commit:
    """Parse a commit message into a :class:`Commit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(type="", scope=None, subject=header)

    scope = (match.group("scope") or "").strip() or None
    note = _breaking_note(lines[1:])
    return Commit(
        type=match.group("type").lower(),
        scope=scope,
        subject=match.group("subject"),
        breaking=bool(match.group("bang")) or note is not None,
        breaking_note=note or None,
    )


def _breaking_note(lines: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, or ``None`` if absent.

    The note continues over following lines until a blank line or the next
    footer token.
    """
    for index, line in enumerate(lines):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("note").strip()]
        for continuation in lines[index + 1 :]:
            if not continuation.strip() or _FOOTER_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def _as_commits(commits: Iterable[Commit | str]) -> list[Commit]:
    return [c if isinstance(c, Commit) else parse_commit(c) for c in commits]


def next_version(base: str, commits: Iterable[Commit | str]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version after ``base``.

    ``commits`` may be :class:`Commit` objects or raw messages.  Raises
    :class:`ValueError` if ``base`` is not a plain ``MAJOR.MINOR.PATCH``.
    """
    match = _VERSION_RE.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(part) for part in match.groups())

    parsed = _as_commits(commits)
    breaking = any(c.breaking for c in parsed)
    feature = any(c.type == "feat" for c in parsed)
    fix = any(c.type == "fix" for c in parsed)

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


def _section(commit: Commit) -> str:
    if commit.breaking:
        return "breaking"
    if commit.type in ("feat", "fix"):
        return commit.type
    return "other"


def _entry(commit: Commit, section: str) -> str:
    if not commit.conventional:
        return f"- {commit.subject}"
    if section == "other":
        scope = f"({commit.scope})" if commit.scope else ""
        return f"- {commit.type}{scope}: {commit.subject}"
    text = f"**{commit.scope}:** {commit.subject}" if commit.scope else commit.subject
    if section == "breaking" and commit.breaking_note:
        text += f" — {commit.breaking_note}"
    return f"- {text}"


def render_release_notes(
    version: str, commits: Iterable[Commit | str], date: str | None = None
) -> str:
    """Render grouped Markdown release notes for ``version``.

    Empty groups are omitted; a release without commits gets a
    ``No changes.`` line.  The result ends with a single newline.
    """
    heading = f"## {version}" + (f" - {date}" if date else "")
    grouped: dict[str, list[Commit]] = {key: [] for key, _ in _SECTIONS}
    for commit in _as_commits(commits):
        grouped[_section(commit)].append(commit)

    out = [heading]
    for key, title in _SECTIONS:
        entries = sorted(
            grouped[key],
            key=lambda c: (c.scope or "", c.subject, c.type, c.breaking_note or ""),
        )
        if entries:
            out += ["", f"### {title}", ""]
            out += [_entry(commit, key) for commit in entries]
    if len(out) == 1:
        out += ["", "No changes."]
    return "\n".join(out) + "\n"
