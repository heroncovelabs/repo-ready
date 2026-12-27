"""Conventional Commits parser and deterministic SemVer changelog builder.

``parse_commit`` turns a full commit message (header, optional body and
footers) into a :class:`Commit`, ``next_version`` derives the next semantic
version from a base version and a list of commits, and
``render_release_notes`` renders grouped Markdown release notes ordered as
Breaking Changes, Features, Fixes, and Other Changes.

Pre-1.0 rule (``0.y.z``): the public API is not yet stable, so every bump is
shifted down one level -- breaking changes bump the minor version and
features bump the patch version.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

# ``type(scope)!: subject`` per https://www.conventionalcommits.org/.
_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9_-]*)"
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<bang>!)?"
    r":[ \t]+(?P<subject>\S.*)$"
)
# ``BREAKING CHANGE: note`` or ``BREAKING-CHANGE: note`` footer.
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE:[ \t]*(?P<note>.*)$")
# Any git-trailer style footer token, which ends a multi-line footer value.
_FOOTER_TOKEN_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9-]*|BREAKING CHANGE)(?::[ \t]| #)")
_SEMVER_RE = re.compile(
    r"^(?P<prefix>v?)(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

GROUP_TITLES = ("Breaking Changes", "Features", "Fixes", "Other Changes")

BUMP_NONE = "none"
BUMP_PATCH = "patch"
BUMP_MINOR = "minor"
BUMP_MAJOR = "major"
_BUMP_RANK = {BUMP_NONE: 0, BUMP_PATCH: 1, BUMP_MINOR: 2, BUMP_MAJOR: 3}


@dataclass(frozen=True)
class Commit:
    """One parsed commit message.

    ``type`` is lower-cased and empty for non-conventional messages, whose
    whole header line becomes the ``subject``.
    """

    type: str
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_note: str | None = None
    conventional: bool = True


def parse_commit(message: str) -> Commit:
    """Parse one commit message; non-conventional headers are kept as-is."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(type="", scope=None, subject=header, conventional=False)

    note = _breaking_footer(lines[1:])
    scope = match.group("scope")
    return Commit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or note is not None,
        breaking_note=note or None,
    )


def parse_commits(messages: Iterable[str]) -> list[Commit]:
    """Parse every non-blank message, preserving input order."""
    return [parse_commit(message) for message in messages if message.strip()]


def _breaking_footer(lines: Sequence[str]) -> str | None:
    """Return the BREAKING CHANGE footer text, or ``None`` when absent.

    The footer value continues over following lines until a blank line or
    the next footer token.
    """
    for index, line in enumerate(lines):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("note").strip()]
        for continuation in lines[index + 1 :]:
            if not continuation.strip() or _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def required_bump(commits: Iterable[Commit], *, pre_1_0: bool = False) -> str:
    """Return the bump level (``major``/``minor``/``patch``/``none``)."""
    level = BUMP_NONE
    for commit in commits:
        if commit.breaking:
            candidate = BUMP_MAJOR
        elif commit.type == "feat":
            candidate = BUMP_MINOR
        elif commit.type == "fix":
            candidate = BUMP_PATCH
        else:
            continue
        if _BUMP_RANK[candidate] > _BUMP_RANK[level]:
            level = candidate
    if pre_1_0 and level == BUMP_MAJOR:
        return BUMP_MINOR
    if pre_1_0 and level == BUMP_MINOR:
        return BUMP_PATCH
    return level


def next_version(base: str, commits: Iterable[Commit]) -> str:
    """Return the version following ``base`` (``X.Y.Z``, optional ``v``).

    The ``v`` prefix is preserved; ``base`` is returned unchanged when no
    commit requires a release bump.
    """
    match = _SEMVER_RE.match(base.strip())
    if match is None:
        raise ValueError(f"not a MAJOR.MINOR.PATCH version: {base!r}")
    major, minor, patch = (int(match.group(name)) for name in ("major", "minor", "patch"))

    level = required_bump(commits, pre_1_0=major == 0)
    if level == BUMP_MAJOR:
        major, minor, patch = major + 1, 0, 0
    elif level == BUMP_MINOR:
        minor, patch = minor + 1, 0
    elif level == BUMP_PATCH:
        patch += 1
    return f"{match.group('prefix')}{major}.{minor}.{patch}"


def _group_title(commit: Commit) -> str:
    if commit.breaking:
        return "Breaking Changes"
    if commit.type == "feat":
        return "Features"
    if commit.type == "fix":
        return "Fixes"
    return "Other Changes"


def _sort_key(commit: Commit) -> tuple[str, str, str, str]:
    return (commit.scope or "", commit.subject.lower(), commit.subject, commit.type)


def _render_entry(commit: Commit) -> list[str]:
    prefix = f"**{commit.scope}:** " if commit.scope else ""
    lines = [f"- {prefix}{commit.subject}"]
    if commit.breaking_note:
        lines.append(f"  - {commit.breaking_note}")
    return lines


def render_release_notes(version: str, commits: Iterable[Commit], *, date: str | None = None) -> str:
    """Render Markdown release notes; empty groups are omitted.

    Entries are sorted by scope then subject, so the output does not depend
    on the order of ``commits``.
    """
    groups: dict[str, list[Commit]] = {title: [] for title in GROUP_TITLES}
    for commit in commits:
        groups[_group_title(commit)].append(commit)

    heading = f"## {version} ({date})" if date else f"## {version}"
    lines = [heading]
    for title in GROUP_TITLES:
        if not groups[title]:
            continue
        lines.extend(["", f"### {title}", ""])
        for commit in sorted(groups[title], key=_sort_key):
            lines.extend(_render_entry(commit))
    if len(lines) == 1:
        lines.extend(["", "_No changes._"])
    return "\n".join(lines) + "\n"
