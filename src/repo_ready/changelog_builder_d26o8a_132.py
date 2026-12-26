"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` splits a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ convention into its type, optional
scope, breaking marker (``!`` or a ``BREAKING CHANGE:`` /
``BREAKING-CHANGE:`` footer) and subject.  Messages that do not follow the
convention are still returned, flagged with ``conventional=False``.

``next_version`` computes the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits:

- for ``>= 1.0.0``: breaking changes bump major, ``feat`` bumps minor and
  ``fix``/``perf`` bump patch;
- for ``0.x`` (pre-1.0): every level shifts down one place, so breaking
  changes bump minor and ``feat``/``fix``/``perf`` bump patch.  A release
  never reaches ``1.0.0`` automatically.

Other types and non-conventional commits do not trigger a release, in which
case the base version is returned unchanged.

``render_release_notes`` renders Markdown grouped into "Breaking Changes",
"Features", "Bug Fixes" and "Other Changes" (in that order, empty groups
omitted).  Entries in each group are sorted by scope and subject, so the
output does not depend on the order of the input commits.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional, Union

__all__ = [
    "ConventionalCommit",
    "bump_level",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?: (?P<subject>.*\S)\s*$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<note>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9-]*|BREAKING CHANGE)(?:: | #)")
_VERSION_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_MINOR_TYPES = frozenset({"feat"})
_PATCH_TYPES = frozenset({"fix", "perf"})
_LEVEL_RANK = {"patch": 1, "minor": 2, "major": 3}


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    For non-conventional messages ``type`` and ``scope`` are ``None``,
    ``breaking`` is ``False`` and ``subject`` is the first line.
    """

    type: Optional[str]
    scope: Optional[str]
    subject: str
    breaking: bool = False
    breaking_note: Optional[str] = None
    conventional: bool = True


CommitLike = Union[str, ConventionalCommit]


def _breaking_note(body_lines: list[str]) -> Optional[str]:
    """Return the text of the first ``BREAKING CHANGE`` footer, if any.

    The note continues over following lines until a blank line or the next
    footer token.
    """
    for index, line in enumerate(body_lines):
        match = _BREAKING_FOOTER_RE.match(line)
        if not match:
            continue
        parts = [match.group("note").strip()]
        for follow in body_lines[index + 1 :]:
            if not follow.strip() or _FOOTER_TOKEN_RE.match(follow):
                break
            parts.append(follow.strip())
        return " ".join(part for part in parts if part)
    return None


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a single commit message."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    raw_scope = match.group("scope") if match else None
    if not match or (raw_scope is not None and not raw_scope.strip()):
        return ConventionalCommit(
            type=None, scope=None, subject=header, conventional=False
        )

    note = _breaking_note(lines[1:])
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=raw_scope.strip() if raw_scope else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or note is not None,
        breaking_note=note or None,
    )


def _as_commits(commits: Iterable[CommitLike]) -> list[ConventionalCommit]:
    return [c if isinstance(c, ConventionalCommit) else parse_commit(c) for c in commits]


def _commit_level(commit: ConventionalCommit) -> Optional[str]:
    if not commit.conventional:
        return None
    if commit.breaking:
        return "major"
    if commit.type in _MINOR_TYPES:
        return "minor"
    if commit.type in _PATCH_TYPES:
        return "patch"
    return None


def bump_level(commits: Iterable[CommitLike]) -> Optional[str]:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` (no release)."""
    levels = [_commit_level(c) for c in _as_commits(commits)]
    ranked = [level for level in levels if level is not None]
    return max(ranked, key=_LEVEL_RANK.__getitem__) if ranked else None


def next_version(base: str, commits: Iterable[CommitLike]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version after ``base``.

    Raises ``ValueError`` if ``base`` is not a plain ``MAJOR.MINOR.PATCH``.
    """
    match = _VERSION_RE.match(base.strip())
    if not match:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(part) for part in match.groups())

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


def _section_of(commit: ConventionalCommit) -> str:
    if commit.breaking:
        return "Breaking Changes"
    if commit.type == "feat":
        return "Features"
    if commit.type == "fix":
        return "Bug Fixes"
    return "Other Changes"


def _entry(commit: ConventionalCommit, section: str) -> str:
    if not commit.conventional:
        return commit.subject
    if section == "Other Changes":
        label = f"{commit.type}({commit.scope})" if commit.scope else commit.type
    else:
        label = commit.scope
    text = f"**{label}:** {commit.subject}" if label else commit.subject
    if commit.breaking_note and commit.breaking_note != commit.subject:
        text += f" — {commit.breaking_note}"
    return text


_SECTIONS = ("Breaking Changes", "Features", "Bug Fixes", "Other Changes")


def render_release_notes(
    version: str, commits: Iterable[CommitLike], date: Optional[str] = None
) -> str:
    """Render grouped Markdown release notes for ``version``."""
    groups: dict[str, list[tuple[str, str, str]]] = {name: [] for name in _SECTIONS}
    for commit in _as_commits(commits):
        if not commit.subject:
            continue
        section = _section_of(commit)
        sort_key = (commit.scope or "", commit.subject)
        groups[section].append((*sort_key, _entry(commit, section)))

    heading = f"## {version} ({date})" if date else f"## {version}"
    lines = [heading]
    for name in _SECTIONS:
        entries = sorted(groups[name])
        if not entries:
            continue
        lines += ["", f"### {name}", ""]
        lines += [f"- {text}" for *_, text in entries]
    if len(lines) == 1:
        lines += ["", "_No changes._"]
    return "\n".join(lines) + "\n"
