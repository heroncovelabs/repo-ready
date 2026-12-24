"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` splits a commit message into its `Conventional Commits
<https://www.conventionalcommits.org/>`_ parts: ``type``, optional
``scope``, the ``!`` breaking marker, the ``subject`` and any
``BREAKING CHANGE:`` (or ``BREAKING-CHANGE:``) footer.  Messages whose header
does not follow the convention are still returned, flagged with
``conventional=False`` and the first line as subject.

``next_version`` computes the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits:

- a breaking change bumps MAJOR (MINOR while the base is ``0.x``);
- a ``feat`` bumps MINOR;
- a ``fix`` or ``perf`` bumps PATCH;
- anything else (including non-conventional commits) does not bump, so the
  base version is returned unchanged.

``render_release_notes`` renders Markdown grouped into Breaking Changes,
Features, Bug Fixes and Other Changes, in that order.  Every commit appears
in exactly one section, and entries inside a section are sorted, so the output
does not depend on the order of the input commits.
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
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?: (?P<subject>.*\S)\s*$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<value>.*)$")
_FOOTER_RE = re.compile(r"^(?:BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?:: | #)")
_VERSION_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_PATCH_TYPES = frozenset({"fix", "perf"})
_SECTIONS = ("Breaking Changes", "Features", "Bug Fixes", "Other Changes")


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` and ``scope`` are ``None`` for non-conventional messages (and
    ``scope`` also when omitted).  ``breaking_description`` holds the text of
    a ``BREAKING CHANGE`` footer, if any.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_description: str | None = None
    conventional: bool = True


def parse_commit(message: str) -> ConventionalCommit:
    """Parse one commit message; raise ``ValueError`` if it is empty."""
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message is empty")

    header = _HEADER_RE.match(lines[0].strip())
    if header is None:
        return ConventionalCommit(
            type=None, scope=None, subject=lines[0].strip(), conventional=False
        )

    description = _breaking_footer(lines[1:])
    scope = (header.group("scope") or "").strip() or None
    return ConventionalCommit(
        type=header.group("type").lower(),
        scope=scope,
        subject=header.group("subject").strip(),
        breaking=bool(header.group("bang")) or description is not None,
        breaking_description=description,
    )


def _breaking_footer(body: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text (with continuation lines)."""
    for index, line in enumerate(body):
        match = _BREAKING_FOOTER_RE.match(line.strip())
        if match is None:
            continue
        parts = [match.group("value").strip()]
        for continuation in body[index + 1 :]:
            text = continuation.strip()
            if not text or _FOOTER_RE.match(text):
                break
            parts.append(text)
        return " ".join(part for part in parts if part)
    return None


def _coerce(
    commits: Iterable[str | ConventionalCommit],
) -> list[ConventionalCommit]:
    return [
        c if isinstance(c, ConventionalCommit) else parse_commit(c) for c in commits
    ]


def next_version(base: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version after ``base``.

    ``base`` may carry a leading ``v``; the result never does.  Raise
    ``ValueError`` if ``base`` is not a plain ``MAJOR.MINOR.PATCH`` version.
    """
    match = _VERSION_RE.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(part) for part in match.groups())

    parsed = _coerce(commits)
    if any(c.breaking for c in parsed):
        if major == 0:
            return f"0.{minor + 1}.0"
        return f"{major + 1}.0.0"
    if any(c.type == "feat" for c in parsed):
        return f"{major}.{minor + 1}.0"
    if any(c.type in _PATCH_TYPES for c in parsed):
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def render_release_notes(
    version: str,
    commits: Iterable[str | ConventionalCommit],
    date: str | None = None,
) -> str:
    """Render grouped Markdown release notes for ``version``.

    Empty sections are omitted; with no commits at all the notes contain only
    the heading.  ``date`` (e.g. ``2024-01-31``) is appended to the heading.
    """
    sections: dict[str, list[str]] = {name: [] for name in _SECTIONS}
    for commit in _coerce(commits):
        sections[_section(commit)].append(_entry(commit))

    heading = f"## {version}" + (f" ({date})" if date else "")
    out = [heading]
    for name in _SECTIONS:
        entries = sections[name]
        if entries:
            out += ["", f"### {name}", ""]
            out += [f"- {entry}" for entry in sorted(entries)]
    return "\n".join(out) + "\n"


def _section(commit: ConventionalCommit) -> str:
    if commit.breaking:
        return "Breaking Changes"
    if commit.type == "feat":
        return "Features"
    if commit.type == "fix":
        return "Bug Fixes"
    return "Other Changes"


def _entry(commit: ConventionalCommit) -> str:
    text = commit.breaking_description or commit.subject
    if commit.scope:
        text = f"**{commit.scope}:** {text}"
    if commit.conventional and _section(commit) == "Other Changes":
        text = f"{commit.type}: {text}"
    return text
