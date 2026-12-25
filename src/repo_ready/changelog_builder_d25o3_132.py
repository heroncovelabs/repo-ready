"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` reads a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ format::

    type(scope)!: subject

    optional body

    BREAKING CHANGE: description of the incompatible change

Messages whose header does not match the format are still returned, as
non-conventional commits (``type`` is ``None``) whose subject is the first
line of the message.

``next_version`` derives the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commit messages:

- a breaking change bumps the major version (the minor version while the
  major version is ``0``, since pre-1.0 releases make no stability promise);
- a ``feat`` commit bumps the minor version;
- a ``fix`` commit bumps the patch version;
- any other commit (including non-conventional ones) does not bump anything,
  so the base version is returned unchanged.

``render_release_notes`` produces Markdown grouped into Breaking Changes,
Features, Fixes and Other Changes, in that order.  Entries keep the order of
the input commits, so the same input always yields the same output.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "Commit",
    "build_release",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?: (?P<subject>.*\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<note>.*)$")
_FOOTER_TOKEN_RE = re.compile(
    r"^(?:[A-Za-z][A-Za-z0-9-]*|BREAKING CHANGE)(?:: | #)"
)
_VERSION_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_SECTIONS = (
    ("feat", "Features"),
    ("fix", "Fixes"),
)


@dataclass(frozen=True)
class Commit:
    """A parsed commit message.

    ``type`` is lower-cased and ``None`` for non-conventional messages.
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
    """Parse one commit message into a :class:`Commit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(subject=header)

    scope = (match.group("scope") or "").strip() or None
    note = _breaking_footer(lines[1:])
    return Commit(
        subject=match.group("subject").strip(),
        type=match.group("type").lower(),
        scope=scope,
        breaking=match.group("bang") is not None or note is not None,
        breaking_note=note or None,
    )


def _breaking_footer(lines: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, ``None`` if absent.

    The footer value continues over following lines until the next footer
    token; the lines are joined with single spaces.
    """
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
        raise ValueError(f"expected a MAJOR.MINOR.PATCH version, got {version!r}")
    major, minor, patch = (int(part) for part in match.groups())
    return major, minor, patch


def next_version(base_version: str, messages: Iterable[str]) -> str:
    """Return the version that follows ``base_version`` given ``messages``.

    Raises :class:`ValueError` if ``base_version`` is not ``MAJOR.MINOR.PATCH``.
    """
    major, minor, patch = _parse_version(base_version)
    commits = [parse_commit(message) for message in messages]

    if any(commit.breaking for commit in commits):
        if major == 0:
            return f"0.{minor + 1}.0"
        return f"{major + 1}.0.0"
    if any(commit.type == "feat" for commit in commits):
        return f"{major}.{minor + 1}.0"
    if any(commit.type == "fix" for commit in commits):
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _entry(commit: Commit, text: str) -> str:
    if commit.scope:
        return f"- **{commit.scope}:** {text}"
    return f"- {text}"


def render_release_notes(version: str, messages: Iterable[str]) -> str:
    """Render grouped Markdown release notes for ``version``.

    Breaking commits are listed under Breaking Changes (with their footer
    text when present) and also under their regular type section.
    """
    commits = [parse_commit(message) for message in messages]
    known_types = {commit_type for commit_type, _ in _SECTIONS}

    groups: list[tuple[str, list[str]]] = [
        (
            "Breaking Changes",
            [
                _entry(commit, commit.breaking_note or commit.subject)
                for commit in commits
                if commit.breaking
            ],
        )
    ]
    for commit_type, title in _SECTIONS:
        groups.append(
            (
                title,
                [
                    _entry(commit, commit.subject)
                    for commit in commits
                    if commit.type == commit_type
                ],
            )
        )
    groups.append(
        (
            "Other Changes",
            [
                _entry(commit, commit.subject)
                for commit in commits
                if commit.type not in known_types and commit.subject
            ],
        )
    )

    out = [f"## {version}", ""]
    rendered = [(title, entries) for title, entries in groups if entries]
    if not rendered:
        out.extend(["_No notable changes._", ""])
    for title, entries in rendered:
        out.extend([f"### {title}", "", *entries, ""])
    return "\n".join(out)


def build_release(base_version: str, messages: Iterable[str]) -> tuple[str, str]:
    """Return ``(next_version, release_notes)`` for ``messages``."""
    commits = list(messages)
    version = next_version(base_version, commits)
    return version, render_release_notes(version, commits)
