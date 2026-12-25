"""Conventional Commits parser and deterministic SemVer changelog builder.

``parse_commit`` splits a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ specification into its type,
optional scope, subject and breaking-change markers (a ``!`` before the
colon or a ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footer).  Messages
that do not follow the convention are still returned, flagged as
non-conventional, so no commit is silently dropped.

``next_version`` derives the next semantic version from a base version and
a list of commits:

- ``>= 1.0.0``: a breaking change bumps MAJOR, a ``feat`` bumps MINOR and a
  ``fix`` or ``perf`` bumps PATCH;
- ``0.x.y`` (pre-1.0, where the public API is not yet stable): a breaking
  change bumps MINOR instead of MAJOR, so ``1.0.0`` is never reached
  implicitly; ``feat`` still bumps MINOR and ``fix``/``perf`` bump PATCH.

If no commit warrants a release the base version is returned unchanged.

``render_release_notes`` renders Markdown grouped as Breaking Changes,
Features, Bug Fixes and Other Changes.  Entries within a group are sorted,
so the output depends only on the set of commits, not on their order.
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

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*[^()\s][^()\r\n]*)\))?"
    r"(?P<breaking>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<note>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9-]*|BREAKING CHANGE)(?:: | #)")
_VERSION_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_MINOR_TYPES = frozenset({"feat"})
_PATCH_TYPES = frozenset({"fix", "perf"})

_SECTIONS = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` is lower-cased and ``None`` for non-conventional messages, whose
    whole first line becomes the ``subject``.  ``breaking_note`` holds the
    text of a ``BREAKING CHANGE`` footer, if any.
    """

    header: str
    subject: str
    type: str | None = None
    scope: str | None = None
    breaking: bool = False
    breaking_note: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a single commit message into a :class:`ConventionalCommit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(header=header, subject=header)

    breaking_note = _breaking_footer(lines[1:])
    scope = match.group("scope")
    return ConventionalCommit(
        header=header,
        subject=match.group("subject").strip(),
        type=match.group("type").lower(),
        scope=scope.strip() if scope is not None else None,
        breaking=match.group("breaking") is not None or breaking_note is not None,
        breaking_note=breaking_note,
    )


def _breaking_footer(lines: list[str]) -> str | None:
    """Return the text of the first ``BREAKING CHANGE`` footer, if present.

    The footer value continues over following lines until a blank line or
    the next footer token.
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


def _coerce(commits: Iterable[str | ConventionalCommit]) -> list[ConventionalCommit]:
    return [
        c if isinstance(c, ConventionalCommit) else parse_commit(c) for c in commits
    ]


def next_version(base: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version after ``base``.

    Raises :class:`ValueError` if ``base`` is not a plain semantic version.
    """
    match = _VERSION_RE.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(part) for part in match.groups())

    parsed = _coerce(commits)
    if any(c.breaking for c in parsed):
        if major == 0:
            return f"0.{minor + 1}.0"
        return f"{major + 1}.0.0"
    if any(c.type in _MINOR_TYPES for c in parsed):
        return f"{major}.{minor + 1}.0"
    if any(c.type in _PATCH_TYPES for c in parsed):
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _section(commit: ConventionalCommit) -> str:
    if commit.breaking:
        return "breaking"
    if commit.type in ("feat", "fix"):
        return commit.type
    return "other"


def _entry(commit: ConventionalCommit, section: str) -> str:
    if section == "other":
        return commit.header
    text = commit.subject
    if section == "breaking" and commit.breaking_note:
        text = commit.breaking_note
    return f"**{commit.scope}:** {text}" if commit.scope else text


def render_release_notes(
    version: str,
    commits: Iterable[str | ConventionalCommit],
    date: str | None = None,
) -> str:
    """Render grouped Markdown release notes for ``version``.

    Breaking commits are listed only under Breaking Changes; non-conventional
    commits and other types (``docs``, ``chore``, ...) go under Other Changes.
    """
    groups: dict[str, list[str]] = {key: [] for key, _ in _SECTIONS}
    for commit in _coerce(commits):
        if not commit.header:
            continue
        section = _section(commit)
        groups[section].append(_entry(commit, section))

    heading = f"## {version}" + (f" - {date}" if date else "")
    out = [heading]
    for key, title in _SECTIONS:
        entries = sorted(groups[key])
        if entries:
            out += ["", f"### {title}", ""]
            out += [f"- {entry}" for entry in entries]
    if len(out) == 1:
        out += ["", "No notable changes."]
    return "\n".join(out) + "\n"
