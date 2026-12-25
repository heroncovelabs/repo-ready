"""Conventional Commits parser and deterministic SemVer changelog builder.

``parse_commit`` splits a commit message into its `Conventional Commits
<https://www.conventionalcommits.org/>`_ parts: ``type``, optional
``(scope)``, the breaking ``!`` marker, the ``subject`` and any
``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footer.  Messages whose header
does not follow the convention are kept as non-conventional commits instead
of being rejected, so real-world histories (merge commits, reverts, ...) can
be processed as-is.

``next_version`` derives the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits:

- ``>= 1.0.0``: a breaking change bumps major, ``feat`` bumps minor and
  ``fix``/``perf`` bump patch;
- ``0.x.y`` (pre-1.0, where the minor number signals incompatibility): a
  breaking change bumps minor and ``feat``/``fix``/``perf`` bump patch.

Any other commit leaves the version unchanged.

``render_release_notes`` renders Markdown release notes grouped, in this
order, into *Breaking Changes*, *Features*, *Bug Fixes* and *Other Changes*.
Each commit appears in exactly one section, empty sections are omitted and
entries are sorted by scope then subject, so the output does not depend on
the order in which commits are supplied.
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
    r"(?:\((?P<scope>[^()\r\n]*[^()\s][^()\r\n]*)\))?"
    r"(?P<bang>!)?: +(?P<subject>\S.*?)\s*$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: *(?P<note>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?:: | #)")
_VERSION_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_PATCH_TYPES = frozenset({"fix", "perf"})
_LEVEL_RANK = {"patch": 1, "minor": 2, "major": 3}


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` and ``scope`` are ``None`` for non-conventional commits, whose
    ``subject`` is the first line of the message.  ``breaking_note`` holds the
    ``BREAKING CHANGE`` footer text, if any.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_note: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


def _parse_breaking_note(lines: list[str]) -> str | None:
    """Return the text of the first ``BREAKING CHANGE`` footer in ``lines``.

    The footer value continues over following lines until the next footer
    token, and is collapsed into a single line.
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


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a commit message into a :class:`ConventionalCommit`.

    Raises :class:`ValueError` if the message is empty.
    """
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message is empty")
    header = lines[0].strip()
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(type=None, scope=None, subject=header)

    scope = match.group("scope")
    note = _parse_breaking_note(lines[1:])
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope is not None else None,
        subject=match.group("subject"),
        breaking=match.group("bang") is not None or note is not None,
        breaking_note=note or None,
    )


def _coerce(commits: Iterable[str | ConventionalCommit]) -> list[ConventionalCommit]:
    return [c if isinstance(c, ConventionalCommit) else parse_commit(c) for c in commits]


def bump_level(commits: Iterable[str | ConventionalCommit]) -> str | None:
    """Return the SemVer bump (``"major"``, ``"minor"``, ``"patch"``) the
    commits call for, or ``None`` if none of them is releasable.

    This is the bump for a ``>= 1.0.0`` version; :func:`next_version`
    applies the pre-1.0 rules on top of it.
    """
    level: str | None = None
    for commit in _coerce(commits):
        if commit.breaking:
            candidate = "major"
        elif commit.type == "feat":
            candidate = "minor"
        elif commit.type in _PATCH_TYPES:
            candidate = "patch"
        else:
            continue
        if level is None or _LEVEL_RANK[candidate] > _LEVEL_RANK[level]:
            level = candidate
    return level


def next_version(base: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Return the version following ``base`` (``MAJOR.MINOR.PATCH``, an
    optional leading ``v`` is accepted and dropped) given ``commits``.

    Returns ``base`` normalized unchanged if no commit is releasable.
    Raises :class:`ValueError` for a malformed base version.
    """
    match = _VERSION_RE.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(part) for part in match.groups())

    level = bump_level(commits)
    if major == 0 and level is not None:
        level = "minor" if level == "major" else "patch"

    if level == "major":
        major, minor, patch = major + 1, 0, 0
    elif level == "minor":
        minor, patch = minor + 1, 0
    elif level == "patch":
        patch += 1
    return f"{major}.{minor}.{patch}"


def _format_entry(commit: ConventionalCommit, *, show_type: bool) -> str:
    prefix = f"**{commit.scope}:** " if commit.scope else ""
    if show_type and commit.type is not None:
        prefix = f"{commit.type}: {prefix}"
    entry = f"- {prefix}{commit.subject}"
    if commit.breaking_note and commit.breaking_note != commit.subject:
        entry += f" — {commit.breaking_note}"
    return entry


def _sort_key(commit: ConventionalCommit) -> tuple[str, str, str]:
    return (commit.scope or "", commit.subject, commit.type or "")


def render_release_notes(
    version: str,
    commits: Iterable[str | ConventionalCommit],
    *,
    date: str | None = None,
) -> str:
    """Render grouped Markdown release notes for ``version``.

    ``date`` (e.g. ``"2026-01-31"``) is appended to the heading when given.
    """
    sections: dict[str, list[ConventionalCommit]] = {
        "Breaking Changes": [],
        "Features": [],
        "Bug Fixes": [],
        "Other Changes": [],
    }
    for commit in _coerce(commits):
        if commit.breaking:
            sections["Breaking Changes"].append(commit)
        elif commit.type == "feat":
            sections["Features"].append(commit)
        elif commit.type == "fix":
            sections["Bug Fixes"].append(commit)
        else:
            sections["Other Changes"].append(commit)

    heading = f"## {version}" + (f" ({date})" if date else "")
    lines = [heading]
    for title, entries in sections.items():
        if not entries:
            continue
        lines += ["", f"### {title}", ""]
        show_type = title == "Other Changes"
        lines += [_format_entry(c, show_type=show_type) for c in sorted(entries, key=_sort_key)]
    return "\n".join(lines) + "\n"
