"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` splits a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ convention into its type, optional
scope, subject and breaking-change markers (``!`` after the type/scope or a
``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footer).  Messages whose header
does not follow the convention are still returned, flagged as
non-conventional, so they can be reported under "Other Changes".

``next_version`` computes the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits:

- ``>= 1.0.0``: breaking change -> major, ``feat`` -> minor, ``fix`` -> patch;
- ``0.y.z`` (pre-1.0): breaking change -> minor, ``feat`` -> minor,
  ``fix`` -> patch, since the public API is not considered stable yet;
- no breaking change, ``feat`` or ``fix``: the base version is returned.

``render_release_notes`` renders grouped Markdown in a fixed section order
(breaking changes, features, bug fixes, other changes) with entries sorted
by scope and subject, so the output does not depend on commit order.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, NamedTuple, Union

__all__ = [
    "ConventionalCommit",
    "Release",
    "build_release",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?: (?P<subject>.*\S)\s*$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<text>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9-]*|BREAKING CHANGE)(?:: | #)")
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_SECTION_TITLES = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` is lower-cased and empty for non-conventional messages, whose
    ``subject`` is the whole first line.  ``breaking_note`` holds the text of
    a ``BREAKING CHANGE`` footer, if any.
    """

    type: str
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_note: str | None = None
    conventional: bool = True


CommitLike = Union[str, ConventionalCommit]


class Release(NamedTuple):
    version: str
    notes: str


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a commit ``message`` into a :class:`ConventionalCommit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(
            type="", scope=None, subject=header, conventional=False
        )

    scope = (match.group("scope") or "").strip() or None
    breaking_note = _breaking_footer(lines[1:])
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or breaking_note is not None,
        breaking_note=breaking_note,
    )


def _breaking_footer(lines: list[str]) -> str | None:
    """Return the text of the first ``BREAKING CHANGE`` footer in ``lines``.

    Continuation lines are joined until a blank line or another footer.
    """
    for index, line in enumerate(lines):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("text").strip()]
        for continuation in lines[index + 1 :]:
            if not continuation.strip() or _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def _as_commits(commits: Iterable[CommitLike]) -> list[ConventionalCommit]:
    return [c if isinstance(c, ConventionalCommit) else parse_commit(c) for c in commits]


def next_version(base_version: str, commits: Iterable[CommitLike]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version after ``base_version``.

    ``base_version`` may carry a leading ``v``; the result never does.
    Raises :class:`ValueError` if ``base_version`` is not a plain SemVer core.
    """
    match = _VERSION_RE.match(base_version.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base_version!r}")
    major, minor, patch = (int(match.group(k)) for k in ("major", "minor", "patch"))

    parsed = _as_commits(commits)
    breaking = any(c.breaking for c in parsed)
    feature = any(c.type == "feat" for c in parsed)
    fix = any(c.type == "fix" for c in parsed)

    if breaking and major > 0:
        return f"{major + 1}.0.0"
    if breaking or feature:
        return f"{major}.{minor + 1}.0"
    if fix:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _section_of(commit: ConventionalCommit) -> str:
    if commit.breaking:
        return "breaking"
    if commit.type in ("feat", "fix"):
        return commit.type
    return "other"


def _entry(commit: ConventionalCommit, section: str) -> str:
    text = commit.subject
    if section == "breaking" and commit.breaking_note:
        text = commit.breaking_note
    if commit.scope:
        text = f"**{commit.scope}:** {text}"
    if section == "other" and commit.type:
        text = f"{commit.type}: {text}"
    return f"- {text}"


def render_release_notes(
    version: str, commits: Iterable[CommitLike], date: str | None = None
) -> str:
    """Render grouped Markdown release notes for ``version``.

    Breaking commits are listed only under "Breaking Changes" (using the
    footer text when present).  Empty sections are omitted.
    """
    heading = f"## {version}" + (f" ({date})" if date else "")
    grouped: dict[str, list[ConventionalCommit]] = {key: [] for key, _ in _SECTION_TITLES}
    for commit in _as_commits(commits):
        grouped[_section_of(commit)].append(commit)

    blocks = [heading]
    for key, title in _SECTION_TITLES:
        entries = sorted(
            grouped[key],
            key=lambda c: (c.scope or "", c.subject, c.type, c.breaking_note or ""),
        )
        if entries:
            lines = [f"### {title}", ""] + [_entry(c, key) for c in entries]
            blocks.append("\n".join(lines))
    if len(blocks) == 1:
        blocks.append("_No changes._")
    return "\n\n".join(blocks) + "\n"


def build_release(
    base_version: str, commits: Iterable[CommitLike], date: str | None = None
) -> Release:
    """Compute the next version and its release notes in one step."""
    parsed = _as_commits(commits)
    version = next_version(base_version, parsed)
    return Release(version, render_release_notes(version, parsed, date))
