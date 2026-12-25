"""Parse Conventional Commits and build the next SemVer version and release notes.

Pure standard library.  :func:`parse_commit` turns one commit message into a
:class:`ConventionalCommit`.  A message whose header does not follow
``type(scope)!: subject`` is kept as a non-conventional commit so it still
shows up in the release notes.

:func:`next_version` bumps a ``MAJOR.MINOR.PATCH`` base version from a list of
commit messages:

- ``1.0.0`` and later: a breaking change bumps major, ``feat`` bumps minor,
  ``fix`` or ``perf`` bumps patch.
- ``0.x`` (pre-1.0): a breaking change or ``feat`` bumps minor, ``fix`` or
  ``perf`` bumps patch.  Nothing ever bumps to ``1.0.0`` on its own.

Commits that are not releasable (``docs``, ``chore``, non-conventional, ...)
leave the version unchanged.

:func:`render_release_notes` renders Markdown grouped into Breaking Changes,
Features, Bug Fixes and Other Changes, in that order.  Entries in each section
are sorted (unscoped first, then by scope and subject) so the output depends
only on the set of commits, not their order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "ConventionalCommit",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?: +(?P<subject>\S.*)$"
)
_BREAKING_FOOTER = re.compile(r"^BREAKING[ -]CHANGE: *(?P<note>.*)$")
_FOOTER = re.compile(r"^(?:BREAKING CHANGE|[A-Za-z0-9-]+)(?:: | #)")
_VERSION = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_MINOR_TYPES = frozenset({"feat"})
_PATCH_TYPES = frozenset({"fix", "perf"})


@dataclass(frozen=True)
class ConventionalCommit:
    """One parsed commit message.

    ``conventional`` is ``False`` when the header is not a Conventional
    Commit; then ``type`` and ``scope`` are ``None`` and ``subject`` is the
    first line of the message.  ``breaking_note`` holds the text of a
    ``BREAKING CHANGE`` footer, if any.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool
    breaking_note: str | None
    conventional: bool


def parse_commit(message: str) -> ConventionalCommit:
    """Parse ``message`` into a :class:`ConventionalCommit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER.match(header)
    if match is None:
        return ConventionalCommit(
            type=None,
            scope=None,
            subject=header,
            breaking=False,
            breaking_note=None,
            conventional=False,
        )
    note = _breaking_note(lines[1:])
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=(match.group("scope") or "").strip() or None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or note is not None,
        breaking_note=note,
        conventional=True,
    )


def _breaking_note(body: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text from ``body``, or ``None``.

    The note continues over following lines until a blank line or the next
    footer token.
    """
    for index, line in enumerate(body):
        match = _BREAKING_FOOTER.match(line)
        if match is None:
            continue
        parts = [match.group("note").strip()]
        for continuation in body[index + 1 :]:
            if not continuation.strip() or _FOOTER.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def next_version(base: str, messages: Iterable[str]) -> str:
    """Return the version following ``base`` for the commit ``messages``.

    Raises :class:`ValueError` if ``base`` is not ``MAJOR.MINOR.PATCH``.
    """
    match = _VERSION.match(base)
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(part) for part in match.groups())
    commits = [parse_commit(message) for message in messages]

    if any(commit.breaking for commit in commits):
        bump = "major" if major > 0 else "minor"
    elif any(commit.type in _MINOR_TYPES for commit in commits):
        bump = "minor"
    elif any(commit.type in _PATCH_TYPES for commit in commits):
        bump = "patch"
    else:
        return base

    if bump == "major":
        return f"{major + 1}.0.0"
    if bump == "minor":
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def render_release_notes(version: str, messages: Iterable[str]) -> str:
    """Render grouped Markdown release notes for ``version``.

    Breaking commits are listed under Breaking Changes (with the footer note
    when present) and again under the section for their type.
    """
    commits = [parse_commit(message) for message in messages]
    commits = [commit for commit in commits if commit.subject]

    sections = (
        ("Breaking Changes", [c for c in commits if c.breaking], True),
        ("Features", [c for c in commits if c.type in _MINOR_TYPES], False),
        ("Bug Fixes", [c for c in commits if c.type in _PATCH_TYPES], False),
        (
            "Other Changes",
            [c for c in commits if c.type not in _MINOR_TYPES | _PATCH_TYPES],
            False,
        ),
    )

    out = [f"## {version}"]
    for title, entries, use_note in sections:
        if not entries:
            continue
        lines = sorted(_entry(commit, use_note) for commit in entries)
        out.extend(["", f"### {title}", ""])
        out.extend(line for _, line in lines)
    if len(out) == 1:
        out.extend(["", "_No changes._"])
    return "\n".join(out) + "\n"


def _entry(commit: ConventionalCommit, use_note: bool) -> tuple[tuple[str, str], str]:
    """Return a ``(sort key, Markdown bullet)`` pair for ``commit``."""
    text = commit.breaking_note if use_note and commit.breaking_note else commit.subject
    scope = commit.scope or ""
    prefix = f"**{scope}:** " if scope else ""
    return (scope, text), f"- {prefix}{text}"
