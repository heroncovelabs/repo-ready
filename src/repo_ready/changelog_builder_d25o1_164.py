"""Conventional Commits parsing, SemVer bumping and release-note rendering.

``parse_commit`` turns a commit message into a :class:`Commit`, following the
`Conventional Commits 1.0.0 <https://www.conventionalcommits.org/>`_ header
grammar ``type(scope)!: subject`` plus ``BREAKING CHANGE:`` /
``BREAKING-CHANGE:`` footers.  Messages that do not match the grammar are
still returned, flagged as non-conventional, so no commit is ever dropped.

``next_version`` computes the next ``MAJOR.MINOR.PATCH`` from a base version:

- a breaking change bumps MAJOR, ``feat`` bumps MINOR, ``fix``/``perf`` bump
  PATCH, anything else leaves the version unchanged;
- before 1.0.0 (``0.y.z``) every bump shifts down one level, so a breaking
  change bumps MINOR and ``feat``/``fix``/``perf`` bump PATCH.

``render_release_notes`` renders grouped Markdown with sections in a fixed
order (breaking changes, features, bug fixes, other changes) and entries
sorted within each section, so the output does not depend on commit order.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

__all__ = ["Commit", "parse_commit", "next_version", "render_release_notes"]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\([ \t]*(?P<scope>[^()\s][^()\r\n]*?)[ \t]*\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<text>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9-]*: |[A-Za-z][A-Za-z0-9-]* #)")
_VERSION_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_MAJOR, _MINOR, _PATCH = 3, 2, 1
_TYPE_BUMPS = {"feat": _MINOR, "fix": _PATCH, "perf": _PATCH}


@dataclass(frozen=True)
class Commit:
    """A parsed commit message.

    For non-conventional messages ``type`` and ``scope`` are ``None``,
    ``breaking`` is ``False`` and ``subject`` is the first message line.
    ``breaking_description`` is the ``BREAKING CHANGE`` footer text when
    present, otherwise the subject of a ``!`` commit, otherwise ``None``.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_description: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


def _breaking_footer(body_lines: list[str]) -> str | None:
    """Return the first ``BREAKING CHANGE`` footer value, including continuations."""
    for index, line in enumerate(body_lines):
        match = _BREAKING_FOOTER_RE.match(line)
        if not match:
            continue
        parts = [match.group("text").strip()]
        for follow in body_lines[index + 1 :]:
            if not follow.strip() or _FOOTER_TOKEN_RE.match(follow):
                break
            parts.append(follow.strip())
        return " ".join(part for part in parts if part)
    return None


def parse_commit(message: str) -> Commit:
    """Parse a commit message into a :class:`Commit`."""
    lines = message.strip().splitlines() or [""]
    header = lines[0].strip()
    match = _HEADER_RE.match(header)
    if not match:
        return Commit(type=None, scope=None, subject=header)

    subject = match.group("subject").strip()
    footer = _breaking_footer(lines[1:])
    breaking = bool(match.group("bang")) or footer is not None
    return Commit(
        type=match.group("type").lower(),
        scope=match.group("scope"),
        subject=subject,
        breaking=breaking,
        breaking_description=(footer or subject) if breaking else None,
    )


def _coerce(commits: Iterable[Commit | str]) -> list[Commit]:
    return [c if isinstance(c, Commit) else parse_commit(c) for c in commits]


def next_version(base: str, commits: Iterable[Commit | str]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` after ``base`` for ``commits``.

    ``base`` may carry a leading ``v``; the result never does.  If no commit
    warrants a release, ``base`` is returned normalized and unchanged.
    """
    match = _VERSION_RE.match(base.strip())
    if not match:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(part) for part in match.groups())

    bump = 0
    for commit in _coerce(commits):
        level = _MAJOR if commit.breaking else _TYPE_BUMPS.get(commit.type or "", 0)
        bump = max(bump, level)

    if major == 0 and bump > _PATCH:
        bump -= 1
    if bump == _MAJOR:
        return f"{major + 1}.0.0"
    if bump == _MINOR:
        return f"{major}.{minor + 1}.0"
    if bump == _PATCH:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _entry(text: str, scope: str | None) -> str:
    return f"- **{scope}:** {text}" if scope else f"- {text}"


def _other_entry(commit: Commit) -> str:
    if not commit.conventional:
        return f"- {commit.subject}"
    scope = f"({commit.scope})" if commit.scope else ""
    return f"- {commit.type}{scope}: {commit.subject}"


def render_release_notes(version: str, commits: Iterable[Commit | str]) -> str:
    """Render grouped Markdown release notes for ``version``.

    Breaking commits are listed under "Breaking Changes" with their breaking
    description and additionally under their own type's section.
    """
    parsed = _coerce(commits)

    def scoped(items: Iterable[tuple[str | None, str]]) -> list[str]:
        ordered = sorted(items, key=lambda item: (item[0] or "", item[1]))
        return [_entry(text, scope) for scope, text in ordered]

    sections = [
        (
            "Breaking Changes",
            scoped(
                (c.scope, c.breaking_description or c.subject)
                for c in parsed
                if c.breaking
            ),
        ),
        ("Features", scoped((c.scope, c.subject) for c in parsed if c.type == "feat")),
        ("Bug Fixes", scoped((c.scope, c.subject) for c in parsed if c.type == "fix")),
        (
            "Other Changes",
            sorted(_other_entry(c) for c in parsed if c.type not in ("feat", "fix")),
        ),
    ]

    out = [f"## {version}"]
    for title, entries in sections:
        if entries:
            out.extend(["", f"### {title}", "", *entries])
    if len(out) == 1:
        out.extend(["", "No changes."])
    return "\n".join(out) + "\n"
