"""Parse Conventional Commits and build SemVer release notes.

Pure standard library.  :func:`parse_commit` turns one commit message into a
:class:`ConventionalCommit`; messages whose header does not follow
``type(scope)!: subject`` are kept as non-conventional commits so nothing is
silently dropped.

:func:`next_version` derives the next ``MAJOR.MINOR.PATCH`` version from a base
version and the commit messages since it:

- From ``1.0.0`` on, a breaking change bumps major, a ``feat`` bumps minor and
  a ``fix`` bumps patch.
- Before ``1.0.0`` (``0.x.y``), anything may change at any time, so a breaking
  change only bumps minor and a ``feat`` or ``fix`` bumps patch.
- Without a breaking change, ``feat`` or ``fix`` the base version is returned.

:func:`render_release_notes` groups the commits into Markdown sections in
:data:`SECTIONS` order.  Entries within a section are sorted by scope and
subject, so the output does not depend on the order of the input commits.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "SECTIONS",
    "ConventionalCommit",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

#: Release note section titles, in render order.
BREAKING_SECTION = "Breaking Changes"
FEATURES_SECTION = "Features"
FIXES_SECTION = "Bug Fixes"
OTHER_SECTION = "Other Changes"
SECTIONS: tuple[str, ...] = (BREAKING_SECTION, FEATURES_SECTION, FIXES_SECTION, OTHER_SECTION)

_HEADER = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER = re.compile(r"^BREAKING[ -]CHANGE: (?P<note>.*)$")
_FOOTER_TOKEN = re.compile(r"^(?:BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?:: | #)")
_VERSION = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")


@dataclass(frozen=True)
class ConventionalCommit:
    """One parsed commit message.

    ``type`` is lower-cased and empty for non-conventional commits, whose
    ``subject`` is the first line of the message.  ``breaking_note`` holds the
    ``BREAKING CHANGE`` footer text, if any.
    """

    type: str
    scope: str | None
    subject: str
    breaking: bool
    breaking_note: str | None
    conventional: bool


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a commit ``message`` into a :class:`ConventionalCommit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER.match(header)
    if match is None:
        return ConventionalCommit(
            type="",
            scope=None,
            subject=header,
            breaking=False,
            breaking_note=None,
            conventional=False,
        )
    note = _breaking_note(lines[1:])
    scope = match.group("scope")
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or note is not None,
        breaking_note=note,
        conventional=True,
    )


def _breaking_note(lines: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text from the body ``lines``.

    The footer value continues over following lines until a blank line or the
    next footer token.
    """
    for index, line in enumerate(lines):
        match = _BREAKING_FOOTER.match(line)
        if match is None:
            continue
        parts = [match.group("note").strip()]
        for continuation in lines[index + 1 :]:
            if not continuation.strip() or _FOOTER_TOKEN.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def next_version(base: str, messages: Iterable[str]) -> str:
    """Return the next version after ``base`` given the commit ``messages``.

    ``base`` must be ``MAJOR.MINOR.PATCH`` with an optional leading ``v``;
    anything else raises :class:`ValueError`.  The result has no prefix.
    """
    match = _VERSION.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(match.group(part)) for part in ("major", "minor", "patch"))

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


def render_release_notes(version: str, messages: Iterable[str]) -> str:
    """Render Markdown release notes for ``version`` from commit ``messages``.

    Empty sections are omitted.  Breaking commits are listed only under
    :data:`BREAKING_SECTION`, with their footer note as a nested item.
    """
    sections: dict[str, list[ConventionalCommit]] = {title: [] for title in SECTIONS}
    for message in messages:
        commit = parse_commit(message)
        sections[_section_for(commit)].append(commit)

    out = [f"## {version}"]
    for title in SECTIONS:
        commits = sorted(sections[title], key=_sort_key)
        if not commits:
            continue
        out.extend(["", f"### {title}", ""])
        for commit in commits:
            out.append(_format_entry(commit, with_type=title == OTHER_SECTION))
            if commit.breaking_note:
                out.append(f"  - {commit.breaking_note}")
    if len(out) == 1:
        out.extend(["", "_No changes._"])
    return "\n".join(out) + "\n"


def _section_for(commit: ConventionalCommit) -> str:
    if commit.breaking:
        return BREAKING_SECTION
    if commit.type == "feat":
        return FEATURES_SECTION
    if commit.type == "fix":
        return FIXES_SECTION
    return OTHER_SECTION


def _sort_key(commit: ConventionalCommit) -> tuple[str, str, str]:
    return (commit.scope or "", commit.subject, commit.type)


def _format_entry(commit: ConventionalCommit, *, with_type: bool) -> str:
    label = commit.scope or ""
    if with_type and commit.type:
        label = f"{commit.type}({label})" if label else commit.type
    return f"- **{label}:** {commit.subject}" if label else f"- {commit.subject}"
