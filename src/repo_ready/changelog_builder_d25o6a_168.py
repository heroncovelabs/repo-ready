"""Conventional Commits parser and deterministic SemVer changelog builder.

``parse_commit`` splits a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ specification into its type, optional
scope, breaking marker (``!`` after the type/scope or a ``BREAKING CHANGE:`` /
``BREAKING-CHANGE:`` footer) and subject.  Messages that do not follow the
convention are still returned, flagged with ``conventional=False``.

``next_version`` derives the next semantic version from a base version and a
list of commit messages:

- ``>= 1.0.0``: breaking change -> major, ``feat`` -> minor, ``fix`` -> patch;
- ``0.x.y`` (pre-1.0): breaking change -> minor, ``feat`` or ``fix`` -> patch.

Commits of any other type (or non-conventional commits) do not trigger a
release, so the base version is returned unchanged.

``render_release_notes`` produces Markdown grouped into Breaking Changes,
Features, Bug Fixes and Other Changes (in that order; empty groups are
omitted).  Entries within a group are sorted by scope and subject so the output
does not depend on the order of the input commits.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "ConventionalCommit",
    "bump_level",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<breaking>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<note>.*)$")
_FOOTER_RE = re.compile(r"^(?:BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?:: | #)")
_VERSION_RE = re.compile(
    r"^(?P<prefix>v?)(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)"
    r"\.(?P<patch>0|[1-9]\d*)$"
)

_MAJOR, _MINOR, _PATCH = "major", "minor", "patch"
_LEVEL_RANK = {_PATCH: 1, _MINOR: 2, _MAJOR: 3}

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
    ``subject`` is simply the first line.  ``breaking_note`` holds the text of
    a ``BREAKING CHANGE`` footer, if any.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_note: str | None = None
    body: str = ""

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a single commit message."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    rest = lines[1:]
    body = "\n".join(rest).strip()

    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(type=None, scope=None, subject=header, body=body)

    scope = match.group("scope")
    breaking_note = _breaking_footer(rest)
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("breaking")) or breaking_note is not None,
        breaking_note=breaking_note,
        body=body,
    )


def _breaking_footer(lines: list[str]) -> str | None:
    """Return the text of a ``BREAKING CHANGE`` footer, joining continuations."""
    for index, line in enumerate(lines):
        match = _BREAKING_FOOTER_RE.match(line.strip())
        if match is None:
            continue
        parts = [match.group("note").strip()]
        for continuation in lines[index + 1 :]:
            stripped = continuation.strip()
            if not stripped or _FOOTER_RE.match(stripped):
                break
            parts.append(stripped)
        return " ".join(part for part in parts if part)
    return None


def bump_level(base: str, messages: Iterable[str]) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for no release."""
    pre_one = _parse_version(base)[1] == 0
    level: str | None = None
    for message in messages:
        commit = parse_commit(message)
        if commit.breaking:
            candidate = _MINOR if pre_one else _MAJOR
        elif commit.type == "feat":
            candidate = _PATCH if pre_one else _MINOR
        elif commit.type == "fix":
            candidate = _PATCH
        else:
            continue
        if level is None or _LEVEL_RANK[candidate] > _LEVEL_RANK[level]:
            level = candidate
    return level


def next_version(base: str, messages: Iterable[str]) -> str:
    """Return the next version after ``base`` for the given commit messages.

    ``base`` must be ``MAJOR.MINOR.PATCH`` with an optional ``v`` prefix, which
    is preserved.  The base is returned unchanged when nothing is releasable.
    """
    prefix, major, minor, patch = _parse_version(base)
    level = bump_level(base, messages)
    if level == _MAJOR:
        major, minor, patch = major + 1, 0, 0
    elif level == _MINOR:
        minor, patch = minor + 1, 0
    elif level == _PATCH:
        patch += 1
    return f"{prefix}{major}.{minor}.{patch}"


def _parse_version(version: str) -> tuple[str, int, int, int]:
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(f"invalid version {version!r}: expected MAJOR.MINOR.PATCH")
    return (
        match.group("prefix"),
        int(match.group("major")),
        int(match.group("minor")),
        int(match.group("patch")),
    )


def render_release_notes(
    version: str, messages: Iterable[str], date: str | None = None
) -> str:
    """Render grouped Markdown release notes for ``version``.

    Each commit appears in exactly one group; breaking commits are listed under
    Breaking Changes using their footer note when present.
    """
    groups: dict[str, list[tuple[str, str, str]]] = {key: [] for key, _ in _SECTIONS}
    for message in messages:
        commit = parse_commit(message)
        if not commit.subject:
            continue
        if commit.breaking:
            key, text = "breaking", commit.breaking_note or commit.subject
        elif commit.type in ("feat", "fix"):
            key, text = commit.type, commit.subject
        else:
            key, text = "other", commit.subject
            if commit.type is not None:
                text = f"{commit.type}: {text}"
        groups[key].append((commit.scope or "", text, _format_entry(commit.scope, text)))

    heading = f"## {version}" + (f" ({date})" if date else "")
    out = [heading]
    for key, title in _SECTIONS:
        if groups[key]:
            out.extend(["", f"### {title}", ""])
            out.extend(entry for _, _, entry in sorted(groups[key]))
    if len(out) == 1:
        out.extend(["", "_No changes._"])
    return "\n".join(out) + "\n"


def _format_entry(scope: str | None, text: str) -> str:
    return f"- **{scope}:** {text}" if scope else f"- {text}"
