"""Conventional Commits parser and deterministic SemVer changelog builder.

``parse_commit`` splits a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ specification into its type,
optional scope, breaking-change marker (``!`` in the header or a
``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footer) and subject.  Messages
that do not follow the convention are still accepted; they are flagged as
non-conventional and keep their first line as the subject.

``next_version`` derives the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commit messages:

- any breaking change bumps MAJOR (MINOR while the base is ``0.x``, since
  pre-1.0 releases treat MINOR as the compatibility boundary);
- otherwise any ``feat`` bumps MINOR;
- otherwise any ``fix`` or ``perf`` bumps PATCH;
- otherwise the base version is returned unchanged.

``render_release_notes`` produces Markdown grouped into Breaking Changes,
Features, Bug Fixes and Other Changes, in that order.  Entries within a
section are sorted, so the output does not depend on commit order.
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
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*?)\s*$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<value>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9-]*|BREAKING CHANGE)(?:: | #)")
_VERSION_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_PATCH_TYPES = frozenset({"fix", "perf"})
_SECTIONS = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` is lower-cased and ``None`` for non-conventional messages.
    ``breaking_description`` holds the ``BREAKING CHANGE`` footer text, if any.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool
    breaking_description: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> ConventionalCommit:
    """Parse one commit message; raise ``ValueError`` if it is empty."""
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message is empty")

    header = lines[0].strip()
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(type=None, scope=None, subject=header, breaking=False)

    description = _breaking_footer(lines[1:])
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=(match.group("scope") or "").strip() or None,
        subject=match.group("subject"),
        breaking=bool(match.group("bang")) or description is not None,
        breaking_description=description or None,
    )


def _breaking_footer(body: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text (may be empty), or ``None``."""
    for index, line in enumerate(body):
        found = _BREAKING_FOOTER_RE.match(line)
        if found is None:
            continue
        parts = [found.group("value").strip()]
        for continuation in body[index + 1 :]:
            if not continuation.strip() or _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def bump_level(messages: Iterable[str]) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for *messages*."""
    commits = [parse_commit(message) for message in messages]
    if any(commit.breaking for commit in commits):
        return "major"
    if any(commit.type == "feat" for commit in commits):
        return "minor"
    if any(commit.type in _PATCH_TYPES for commit in commits):
        return "patch"
    return None


def next_version(base: str, messages: Iterable[str]) -> str:
    """Return the version following *base* (``[v]MAJOR.MINOR.PATCH``)."""
    match = _VERSION_RE.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(part) for part in match.groups())

    level = bump_level(messages)
    if level == "major" and major == 0:
        level = "minor"

    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def render_release_notes(
    version: str, messages: Iterable[str], date: str | None = None
) -> str:
    """Render grouped Markdown release notes for *version*."""
    groups: dict[str, list[tuple[str, str, str]]] = {key: [] for key, _ in _SECTIONS}
    for message in messages:
        commit = parse_commit(message)
        groups[_section_of(commit)].append(_entry(commit))

    heading = f"## {version}" + (f" - {date}" if date else "")
    out = [heading, ""]
    for key, title in _SECTIONS:
        if not groups[key]:
            continue
        out.extend([f"### {title}", ""])
        out.extend(text for *_, text in sorted(groups[key]))
        out.append("")
    if len(out) == 2:
        out.extend(["_No changes._", ""])
    return "\n".join(out)


def _section_of(commit: ConventionalCommit) -> str:
    if commit.breaking:
        return "breaking"
    if commit.type in ("feat", "fix"):
        return commit.type
    return "other"


def _entry(commit: ConventionalCommit) -> tuple[str, str, str]:
    """Return ``(scope, subject, line)``; the first two fields are sort keys."""
    text = commit.subject
    if commit.breaking_description:
        text += f" — {commit.breaking_description}"
    if commit.type is not None and _section_of(commit) == "other":
        text += f" ({commit.type})"
    prefix = f"**{commit.scope}:** " if commit.scope else ""
    return (commit.scope or "", commit.subject, f"- {prefix}{text}")
