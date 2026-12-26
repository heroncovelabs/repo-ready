"""Conventional Commits parser and deterministic SemVer changelog builder.

``parse_commit`` splits a commit message into its `Conventional Commits
<https://www.conventionalcommits.org/>`_ parts: type, optional scope,
breaking marker (``!`` in the header or a ``BREAKING CHANGE:`` /
``BREAKING-CHANGE:`` footer) and subject.  Messages that do not follow the
convention are kept as non-conventional commits instead of raising.

``next_version`` derives the next semantic version from a base version and a
list of commits:

- ``>= 1.0.0``: a breaking change bumps major, ``feat`` bumps minor and
  ``fix`` bumps patch;
- ``0.y.z`` (pre-1.0): a breaking change bumps minor instead of major, so a
  project never leaves ``0.x`` implicitly; ``feat`` bumps minor and ``fix``
  bumps patch.

Other types and non-conventional commits do not bump the version.

``render_release_notes`` produces Markdown grouped, in this order, into
breaking changes, features, bug fixes and other changes.  Entries are sorted
within each group, so the output does not depend on the input commit order.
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
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?"
    r": (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<note>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9-]*|BREAKING CHANGE)(?:: | #)")
_VERSION_RE = re.compile(
    r"^(?P<prefix>v?)"
    r"(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_MAJOR, _MINOR, _PATCH = 3, 2, 1


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    For a non-conventional message ``conventional`` is ``False``, ``type`` is
    empty and ``subject`` holds the first line of the message.
    """

    type: str
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_note: str | None = None
    conventional: bool = True


def _breaking_note(body_lines: list[str]) -> str | None:
    """Return the text of the first ``BREAKING CHANGE`` footer, if any.

    The footer value continues over following lines until a blank line or
    the next footer token.
    """
    for index, line in enumerate(body_lines):
        match = _BREAKING_FOOTER_RE.match(line)
        if not match:
            continue
        parts = [match.group("note").strip()]
        for continuation in body_lines[index + 1 :]:
            if not continuation.strip() or _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a commit message into a :class:`ConventionalCommit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if not match:
        return ConventionalCommit(
            type="", scope=None, subject=header, conventional=False
        )

    note = _breaking_note(lines[1:])
    scope = match.group("scope")
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or note is not None,
        breaking_note=note or None,
    )


def _as_commits(
    commits: Iterable[str | ConventionalCommit],
) -> list[ConventionalCommit]:
    return [
        c if isinstance(c, ConventionalCommit) else parse_commit(c) for c in commits
    ]


def _bump_level(commit: ConventionalCommit) -> int:
    if not commit.conventional:
        return 0
    if commit.breaking:
        return _MAJOR
    if commit.type == "feat":
        return _MINOR
    if commit.type == "fix":
        return _PATCH
    return 0


def next_version(base: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Return the version following ``base`` given ``commits``.

    ``base`` must be ``MAJOR.MINOR.PATCH`` with an optional ``v`` prefix,
    which is preserved.  ``base`` is returned unchanged when no commit
    warrants a release.
    """
    match = _VERSION_RE.match(base.strip())
    if not match:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(match.group(k)) for k in ("major", "minor", "patch"))

    level = max((_bump_level(c) for c in _as_commits(commits)), default=0)
    if level == _MAJOR and major == 0:
        level = _MINOR

    if level == _MAJOR:
        major, minor, patch = major + 1, 0, 0
    elif level == _MINOR:
        minor, patch = minor + 1, 0
    elif level == _PATCH:
        patch += 1
    return f"{match.group('prefix')}{major}.{minor}.{patch}"


def _entry(commit: ConventionalCommit) -> str:
    scope = f"**{commit.scope}:** " if commit.scope else ""
    return f"{scope}{commit.subject}"


def render_release_notes(
    version: str,
    commits: Iterable[str | ConventionalCommit],
    date: str | None = None,
) -> str:
    """Render grouped Markdown release notes for ``version``.

    Each commit appears in exactly one group: breaking commits under
    "Breaking Changes", then ``feat`` under "Features", ``fix`` under
    "Bug Fixes" and everything else (including non-conventional commits)
    under "Other Changes".  Empty groups are omitted.
    """
    groups: dict[str, list[str]] = {
        "Breaking Changes": [],
        "Features": [],
        "Bug Fixes": [],
        "Other Changes": [],
    }
    for commit in _as_commits(commits):
        if not commit.conventional:
            groups["Other Changes"].append(commit.subject)
        elif commit.breaking:
            entry = _entry(commit)
            if commit.breaking_note and commit.breaking_note != commit.subject:
                entry = f"{entry} — {commit.breaking_note}"
            groups["Breaking Changes"].append(entry)
        elif commit.type == "feat":
            groups["Features"].append(_entry(commit))
        elif commit.type == "fix":
            groups["Bug Fixes"].append(_entry(commit))
        else:
            scope = f"({commit.scope})" if commit.scope else ""
            groups["Other Changes"].append(f"{commit.type}{scope}: {commit.subject}")

    heading = f"## {version}" + (f" ({date})" if date else "")
    lines = [heading]
    for title, entries in groups.items():
        if not entries:
            continue
        lines += ["", f"### {title}", ""]
        lines += [f"- {entry}" for entry in sorted(entries)]
    if len(lines) == 1:
        lines += ["", "No notable changes."]
    return "\n".join(lines) + "\n"
