"""Conventional Commits parsing, SemVer bumping and release-note rendering.

``parse_commit`` turns a raw commit message into a :class:`Commit`, following
the `Conventional Commits <https://www.conventionalcommits.org/>`_ header
grammar ``type(scope)!: subject`` plus ``BREAKING CHANGE:`` (or
``BREAKING-CHANGE:``) footers.  Messages that do not match the grammar are
kept as non-conventional commits rather than rejected.

``next_version`` computes the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits:

- from ``1.0.0`` on, a breaking change bumps MAJOR, ``feat`` bumps MINOR and
  ``fix``/``perf`` bump PATCH;
- before ``1.0.0`` (``0.y.z``) the public API is not stable, so a breaking
  change bumps MINOR and ``feat``/``fix``/``perf`` bump PATCH;
- if no commit warrants a release the base version is returned unchanged.

``render_release_notes`` produces Markdown grouped into Breaking changes,
Features, Fixes and Other changes (in that order).  Each commit appears in
exactly one group, and commits keep their input order within a group, so the
same input always renders the same output.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

__all__ = ["Commit", "next_version", "parse_commit", "render_release_notes"]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?"
    r": (?P<subject>\S.*)$"
)
_FOOTER_TOKEN_RE = re.compile(r"^(?:BREAKING[ -]CHANGE|[A-Za-z0-9-]+)(?:: | #)")
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<note>.*)$")
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_PATCH_TYPES = frozenset({"fix", "perf"})


@dataclass(frozen=True)
class Commit:
    """A parsed commit message.

    ``type`` is lower-cased and ``scope``/``subject`` are stripped.  For a
    non-conventional message ``conventional`` is ``False``, ``type`` and
    ``scope`` are ``None`` and ``subject`` is the first non-empty line.
    ``breaking_note`` holds the text of the ``BREAKING CHANGE`` footer, if any.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_note: str | None = None
    conventional: bool = True


def parse_commit(message: str) -> Commit:
    """Parse ``message`` as a Conventional Commit."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(type=None, scope=None, subject=header, conventional=False)

    breaking_note = _breaking_footer(lines[1:])
    scope = match.group("scope")
    return Commit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope and scope.strip() else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or breaking_note is not None,
        breaking_note=breaking_note,
    )


def _breaking_footer(body: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text in ``body``, if present.

    The footer value continues on following lines until a blank line or the
    next footer token.
    """
    for index, line in enumerate(body):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("note").strip()]
        for continuation in body[index + 1 :]:
            if not continuation.strip() or _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def next_version(base: str, commits: Iterable[Commit | str]) -> str:
    """Return the next version after ``base`` given ``commits``.

    ``base`` is ``MAJOR.MINOR.PATCH`` with an optional leading ``v``; the
    result never carries the prefix.  Commits may be :class:`Commit` objects
    or raw messages.  Raises :class:`ValueError` for a malformed ``base``.
    """
    match = _VERSION_RE.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(match.group(n)) for n in ("major", "minor", "patch"))

    parsed = [_as_commit(commit) for commit in commits]
    breaking = any(commit.breaking for commit in parsed)
    feature = any(commit.type == "feat" for commit in parsed)
    fix = any(commit.type in _PATCH_TYPES for commit in parsed)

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


def render_release_notes(version: str, commits: Iterable[Commit | str]) -> str:
    """Render grouped Markdown release notes for ``version``.

    Empty groups are omitted; with no commits at all the notes say so.
    """
    groups: dict[str, list[str]] = {
        "Breaking changes": [],
        "Features": [],
        "Fixes": [],
        "Other changes": [],
    }
    for commit in map(_as_commit, commits):
        if commit.breaking:
            entry = _entry(commit)
            if commit.breaking_note and commit.breaking_note != commit.subject:
                entry = f"{entry} — {commit.breaking_note}"
            groups["Breaking changes"].append(entry)
        elif commit.type == "feat":
            groups["Features"].append(_entry(commit))
        elif commit.type == "fix":
            groups["Fixes"].append(_entry(commit))
        elif commit.conventional:
            groups["Other changes"].append(f"{commit.type}: {_entry(commit)}")
        else:
            groups["Other changes"].append(commit.subject)

    lines = [f"## {version}"]
    for title, entries in groups.items():
        if entries:
            lines += ["", f"### {title}", ""]
            lines += [f"- {entry}" for entry in entries]
    if len(lines) == 1:
        lines += ["", "_No changes._"]
    return "\n".join(lines) + "\n"


def _as_commit(commit: Commit | str) -> Commit:
    return commit if isinstance(commit, Commit) else parse_commit(commit)


def _entry(commit: Commit) -> str:
    if commit.scope:
        return f"**{commit.scope}:** {commit.subject}"
    return commit.subject
