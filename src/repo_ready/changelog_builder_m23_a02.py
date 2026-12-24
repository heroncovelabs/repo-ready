"""Conventional Commits parser and deterministic SemVer changelog builder.

``parse_commit`` splits a commit message into its `Conventional Commits
<https://www.conventionalcommits.org/>`_ parts: ``type``, optional
``scope``, the ``!`` breaking marker, the subject and any
``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footer.  Messages whose header
does not follow the convention are kept (``conventional=False``) so they can
still be listed in release notes.

``next_version`` derives the next ``MAJOR.MINOR.PATCH`` from a base version
and a list of commits:

- a breaking change bumps MAJOR (MINOR while the base is ``0.x``);
- a ``feat`` bumps MINOR;
- a ``fix`` or ``perf`` bumps PATCH;
- anything else leaves the version unchanged.

``render_release_notes`` produces Markdown grouped into Breaking Changes,
Features, Bug Fixes and Other Changes, in that order.  Entries within a
section are sorted by scope and subject, so the output depends only on the
set of commits, not on their order.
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
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<note>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9-]*: |[A-Za-z][A-Za-z0-9-]* #)")
_VERSION_RE = re.compile(
    r"^(?P<prefix>v?)(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_PATCH_TYPES = frozenset({"fix", "perf"})

_SECTION_BREAKING = "Breaking Changes"
_SECTION_FEATURES = "Features"
_SECTION_FIXES = "Bug Fixes"
_SECTION_OTHER = "Other Changes"
_SECTION_ORDER = (_SECTION_BREAKING, _SECTION_FEATURES, _SECTION_FIXES, _SECTION_OTHER)


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` is lower-cased and empty for non-conventional messages, whose
    ``subject`` is then the first line of the message.  ``breaking_note`` is
    the text of the ``BREAKING CHANGE`` footer, or ``None`` if there is none.
    """

    type: str
    scope: str | None
    subject: str
    breaking: bool
    breaking_note: str | None
    conventional: bool


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a single commit message into a :class:`ConventionalCommit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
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


def _breaking_note(body_lines: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, joining continuation lines."""
    for index, line in enumerate(body_lines):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("note").strip()]
        for continuation in body_lines[index + 1 :]:
            if not continuation.strip() or _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def _as_commits(commits: Iterable[str | ConventionalCommit]) -> list[ConventionalCommit]:
    return [c if isinstance(c, ConventionalCommit) else parse_commit(c) for c in commits]


def next_version(base: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Return the version that follows ``base`` given ``commits``.

    ``base`` is ``MAJOR.MINOR.PATCH`` with an optional ``v`` prefix, which is
    preserved.  While MAJOR is ``0``, breaking changes bump MINOR instead of
    MAJOR.  Raises :class:`ValueError` for a malformed ``base``.
    """
    match = _VERSION_RE.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(match.group(k)) for k in ("major", "minor", "patch"))

    parsed = _as_commits(commits)
    if any(c.breaking for c in parsed):
        if major == 0:
            minor, patch = minor + 1, 0
        else:
            major, minor, patch = major + 1, 0, 0
    elif any(c.type == "feat" for c in parsed):
        minor, patch = minor + 1, 0
    elif any(c.type in _PATCH_TYPES for c in parsed):
        patch += 1

    return f"{match.group('prefix')}{major}.{minor}.{patch}"


def _section_for(commit: ConventionalCommit) -> str:
    if commit.breaking:
        return _SECTION_BREAKING
    if commit.type == "feat":
        return _SECTION_FEATURES
    if commit.type == "fix":
        return _SECTION_FIXES
    return _SECTION_OTHER


def _entry(commit: ConventionalCommit, section: str) -> str:
    if not commit.conventional:
        return commit.subject
    text = commit.subject
    if section == _SECTION_BREAKING and commit.breaking_note:
        text = f"{commit.subject} ({commit.breaking_note})"
    if section == _SECTION_OTHER:
        prefix = f"{commit.type}({commit.scope})" if commit.scope else commit.type
        return f"{prefix}: {text}"
    if commit.scope:
        return f"**{commit.scope}:** {text}"
    return text


def render_release_notes(
    version: str,
    commits: Iterable[str | ConventionalCommit],
    date: str | None = None,
) -> str:
    """Render grouped Markdown release notes for ``version``.

    Each commit appears exactly once: breaking commits only under Breaking
    Changes.  Non-conventional commits are listed under Other Changes by
    their first line; empty messages are skipped.
    """
    grouped: dict[str, list[tuple[str, str, str]]] = {name: [] for name in _SECTION_ORDER}
    for commit in _as_commits(commits):
        if not commit.subject:
            continue
        section = _section_for(commit)
        entry = _entry(commit, section)
        grouped[section].append((commit.scope or "", commit.subject, entry))

    heading = f"## {version} ({date})" if date else f"## {version}"
    lines = [heading]
    for name in _SECTION_ORDER:
        entries = sorted(grouped[name])
        if not entries:
            continue
        lines.extend(["", f"### {name}", ""])
        lines.extend(f"- {entry}" for _, _, entry in entries)
    if len(lines) == 1:
        lines.extend(["", "_No notable changes._"])
    return "\n".join(lines) + "\n"
