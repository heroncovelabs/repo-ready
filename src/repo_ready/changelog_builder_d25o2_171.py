"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` turns a commit message into a :class:`Commit` following the
`Conventional Commits <https://www.conventionalcommits.org/>`_ header grammar
``type(scope)!: subject``.  A ``BREAKING CHANGE:`` (or ``BREAKING-CHANGE:``)
footer also marks the commit as breaking and supplies its description.
Messages that do not match the grammar are kept as non-conventional commits
rather than rejected.

``next_version`` computes the next ``MAJOR.MINOR.PATCH`` version:

- a breaking change bumps MAJOR, or MINOR while the base is ``0.x``
  (pre-1.0 releases make no stability promise, so breaking changes never
  reach ``1.0.0`` automatically);
- a ``feat`` commit bumps MINOR;
- a ``fix`` or ``perf`` commit bumps PATCH;
- anything else leaves the version unchanged.

``render_release_notes`` renders grouped Markdown with sections in a fixed
order (breaking changes, features, fixes, other changes); entries within a
section are sorted by scope and subject so the output does not depend on the
order commits were supplied in.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "Commit",
    "build_release",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING CHANGE|[A-Za-z][A-Za-z0-9-]*)(?:: | #)(?P<value>.*)$"
)
_BREAKING_TOKENS = frozenset({"BREAKING CHANGE", "BREAKING-CHANGE"})
_VERSION_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_MAJOR, _MINOR, _PATCH = 3, 2, 1
_PATCH_TYPES = frozenset({"fix", "perf"})


@dataclass(frozen=True)
class Commit:
    """A parsed commit message.

    ``type`` and ``scope`` are ``None`` for non-conventional commits, whose
    ``subject`` is the first line of the message.  ``breaking_description``
    is the ``BREAKING CHANGE`` footer text, or the subject when the commit
    is marked breaking only by ``!``.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_description: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> Commit:
    """Parse a single commit message into a :class:`Commit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(type=None, scope=None, subject=header)

    subject = match.group("subject").strip()
    scope = match.group("scope")
    footer_description = _breaking_footer(lines[1:])
    breaking = match.group("bang") is not None or footer_description is not None
    return Commit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=subject,
        breaking=breaking,
        breaking_description=(footer_description or subject) if breaking else None,
    )


def _breaking_footer(body: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text from the message body, if any.

    The footer value continues over following lines until a blank line or
    the next footer token.
    """
    for index, line in enumerate(body):
        match = _FOOTER_RE.match(line)
        if match is None or match.group("token") not in _BREAKING_TOKENS:
            continue
        parts = [match.group("value").strip()]
        for continuation in body[index + 1 :]:
            if not continuation.strip() or _FOOTER_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part) or None
    return None


def _parse_version(version: str) -> tuple[int, int, int]:
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(
            f"invalid base version: {version!r} (expected MAJOR.MINOR.PATCH)"
        )
    major, minor, patch = (int(group) for group in match.groups())
    return major, minor, patch


def _bump_level(commit: Commit) -> int:
    if commit.breaking:
        return _MAJOR
    if commit.type == "feat":
        return _MINOR
    if commit.type in _PATCH_TYPES:
        return _PATCH
    return 0


def next_version(base_version: str, commits: Iterable[Commit]) -> str:
    """Return the next SemVer version after ``base_version`` for ``commits``.

    ``base_version`` may carry a leading ``v``; the result never does.  If no
    commit warrants a release the base version is returned unchanged.
    """
    major, minor, patch = _parse_version(base_version)
    level = max((_bump_level(commit) for commit in commits), default=0)
    if level == _MAJOR and major == 0:
        level = _MINOR
    if level == _MAJOR:
        return f"{major + 1}.0.0"
    if level == _MINOR:
        return f"{major}.{minor + 1}.0"
    if level == _PATCH:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _entry(commit: Commit, text: str) -> str:
    if commit.scope:
        return f"- **{commit.scope}:** {text}"
    return f"- {text}"


def _sort_key(commit: Commit) -> tuple[str, str, str]:
    return (commit.scope or "", commit.subject, commit.type or "")


def render_release_notes(version: str, commits: Iterable[Commit]) -> str:
    """Render grouped Markdown release notes for ``version``.

    Breaking commits are listed under "Breaking Changes" with their breaking
    description and also under the section for their type.  Empty sections
    are omitted.
    """
    ordered = sorted(commits, key=_sort_key)
    sections = [
        (
            "Breaking Changes",
            [_entry(c, c.breaking_description or c.subject) for c in ordered if c.breaking],
        ),
        ("Features", [_entry(c, c.subject) for c in ordered if c.type == "feat"]),
        ("Fixes", [_entry(c, c.subject) for c in ordered if c.type == "fix"]),
        (
            "Other Changes",
            [_entry(c, c.subject) for c in ordered if c.type not in ("feat", "fix")],
        ),
    ]

    lines = [f"## {version}", ""]
    rendered = [(title, entries) for title, entries in sections if entries]
    if not rendered:
        lines.extend(["_No changes._", ""])
    for title, entries in rendered:
        lines.extend([f"### {title}", "", *entries, ""])
    return "\n".join(lines)


def build_release(base_version: str, messages: Iterable[str]) -> tuple[str, str]:
    """Parse ``messages`` and return ``(next_version, release_notes_markdown)``."""
    commits = [parse_commit(message) for message in messages]
    version = next_version(base_version, commits)
    return version, render_release_notes(version, commits)
