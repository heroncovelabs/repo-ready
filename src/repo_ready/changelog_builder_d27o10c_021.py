"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` splits a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ specification into its type,
optional scope, subject and breaking-change markers (a ``!`` before the colon
or a ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footer).  Messages that do
not follow the convention are still returned, flagged as non-conventional,
with their first line as the subject.

``next_version`` computes the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commit messages:

- any breaking change bumps the major version;
- otherwise any ``feat`` bumps the minor version;
- otherwise any ``fix`` bumps the patch version;
- otherwise the base version is returned unchanged.

While the major version is ``0`` the public API is not considered stable, so
every bump is shifted down one level: a breaking change bumps the minor
version and a feature bumps the patch version.

``render_release_notes`` renders grouped Markdown release notes with sections
in a fixed order (breaking changes, features, fixes, other changes).  Entries
are sorted by scope and subject, so the output does not depend on the order
of the input commits.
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

MAJOR = "major"
MINOR = "minor"
PATCH = "patch"

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?: [ \t]*(?P<subject>\S.*?)[ \t]*$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE:[ \t]*(?P<note>.*?)[ \t]*$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9-]*|BREAKING CHANGE)(?:: | #)")
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_SECTIONS = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` and ``scope`` are ``None`` for non-conventional messages;
    ``breaking_note`` holds the text of the first ``BREAKING CHANGE`` footer.
    """

    subject: str
    type: str | None = None
    scope: str | None = None
    breaking: bool = False
    breaking_note: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> ConventionalCommit:
    """Parse one commit message into a :class:`ConventionalCommit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(subject=header)

    breaking_note = _breaking_footer(lines[1:])
    scope = (match.group("scope") or "").strip() or None
    return ConventionalCommit(
        subject=match.group("subject"),
        type=match.group("type").lower(),
        scope=scope,
        breaking=bool(match.group("bang")) or breaking_note is not None,
        breaking_note=breaking_note,
    )


def _breaking_footer(body_lines: list[str]) -> str | None:
    """Return the first ``BREAKING CHANGE`` footer text, including continuations."""
    for index, line in enumerate(body_lines):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("note")]
        for continuation in body_lines[index + 1 :]:
            if not continuation.strip() or _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def bump_level(commits: Iterable[ConventionalCommit]) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for *commits*."""
    level = None
    for commit in commits:
        if commit.breaking:
            return MAJOR
        if commit.type == "feat":
            level = MINOR
        elif commit.type == "fix" and level is None:
            level = PATCH
    return level


def next_version(base: str, messages: Iterable[str]) -> str:
    """Return the version following *base* for the given commit *messages*.

    *base* must be ``MAJOR.MINOR.PATCH`` with an optional leading ``v``; the
    result never carries the ``v`` prefix.
    """
    match = _VERSION_RE.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(match.group(name)) for name in (MAJOR, MINOR, PATCH))

    level = bump_level(parse_commit(message) for message in messages)
    if major == 0 and level is not None:
        level = MINOR if level == MAJOR else PATCH

    if level == MAJOR:
        return f"{major + 1}.0.0"
    if level == MINOR:
        return f"{major}.{minor + 1}.0"
    if level == PATCH:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def render_release_notes(
    version: str, messages: Iterable[str], date: str | None = None
) -> str:
    """Render grouped Markdown release notes for *version*.

    Breaking commits are listed only under "Breaking Changes", using their
    footer text when present.  Empty messages are ignored.
    """
    groups: dict[str, list[tuple[str, str]]] = {key: [] for key, _ in _SECTIONS}
    for message in messages:
        commit = parse_commit(message)
        if not commit.subject:
            continue
        if commit.breaking:
            key, text = "breaking", commit.breaking_note or commit.subject
        elif commit.type in ("feat", "fix"):
            key, text = commit.type, commit.subject
        else:
            key, text = "other", commit.subject
        groups[key].append((commit.scope or "", text))

    heading = f"## {version}" + (f" ({date})" if date else "")
    lines = [heading]
    for key, title in _SECTIONS:
        if not groups[key]:
            continue
        lines.extend(["", f"### {title}", ""])
        for scope, text in sorted(groups[key]):
            prefix = f"**{scope}:** " if scope else ""
            lines.append(f"- {prefix}{text}")
    if len(lines) == 1:
        lines.extend(["", "_No changes._"])
    return "\n".join(lines) + "\n"
