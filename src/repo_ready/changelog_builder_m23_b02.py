"""Conventional Commits parser and deterministic SemVer changelog builder.

``parse_commit`` splits a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ specification into its type,
optional scope, breaking-change marker (``!`` or a ``BREAKING CHANGE:`` /
``BREAKING-CHANGE:`` footer) and subject.  Messages that do not follow the
convention are still returned, flagged as non-conventional.

``next_version`` derives the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commit messages:

- any breaking change bumps MAJOR, ``feat`` bumps MINOR, ``fix`` bumps PATCH;
- before 1.0.0 (``0.y.z``) the public API is not yet stable, so a breaking
  change bumps MINOR and ``feat``/``fix`` bump PATCH;
- when no commit warrants a release the base version is returned unchanged.

``render_release_notes`` renders Markdown grouped into Breaking Changes,
Features, Bug Fixes and Other Changes (in that order, empty groups omitted),
keeping commits in their input order within each group.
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
    r"(?P<bang>!)?: +(?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: *(?P<note>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:[A-Za-z0-9-]+|BREAKING CHANGE)(?:: | #)")
_VERSION_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_LEVELS = ("patch", "minor", "major")


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` is ``None`` (and ``conventional`` is ``False``) when the header
    does not follow the convention; ``subject`` is then the first line.
    ``breaking_note`` is the ``BREAKING CHANGE`` footer text, or the subject
    when the commit is only marked breaking with ``!``.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_note: str | None = None
    body: str = ""

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> ConventionalCommit:
    """Parse one commit message into a :class:`ConventionalCommit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    body = "\n".join(lines[1:]).strip()
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(type=None, scope=None, subject=header, body=body)

    subject = match["subject"].strip()
    footer_note = _breaking_footer(lines[1:])
    breaking = bool(match["bang"]) or footer_note is not None
    scope = match["scope"].strip() if match["scope"] else None
    return ConventionalCommit(
        type=match["type"].lower(),
        scope=scope or None,
        subject=subject,
        breaking=breaking,
        breaking_note=(footer_note or subject) if breaking else None,
        body=body,
    )


def _breaking_footer(lines: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, including continuations."""
    for index, line in enumerate(lines):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match["note"].strip()]
        for continuation in lines[index + 1 :]:
            if not continuation.strip() or _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def bump_level(commits: Iterable[str]) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for *commits*.

    This is the SemVer level the commits call for, before applying the
    pre-1.0 adjustment done by :func:`next_version`.
    """
    level = None
    for message in commits:
        commit = parse_commit(message)
        if commit.breaking:
            return "major"
        if commit.type == "feat":
            level = "minor"
        elif commit.type == "fix" and level is None:
            level = "patch"
    return level


def next_version(base: str, commits: Iterable[str]) -> str:
    """Compute the next ``MAJOR.MINOR.PATCH`` version after *base*.

    Raises :class:`ValueError` when *base* is not a plain SemVer version.
    """
    match = _VERSION_RE.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(part) for part in match.groups())

    level = bump_level(commits)
    if level is not None and major == 0:
        level = _LEVELS[max(_LEVELS.index(level) - 1, 0)]

    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def render_release_notes(version: str, commits: Iterable[str]) -> str:
    """Render grouped Markdown release notes for *version*.

    Breaking commits are listed only under Breaking Changes, using their
    breaking note.  Other conventional types and non-conventional commits
    go under Other Changes.
    """
    groups: dict[str, list[str]] = {
        "Breaking Changes": [],
        "Features": [],
        "Bug Fixes": [],
        "Other Changes": [],
    }
    for message in commits:
        commit = parse_commit(message)
        if not commit.subject:
            continue
        if commit.breaking:
            groups["Breaking Changes"].append(
                _entry(commit.scope, commit.breaking_note or commit.subject)
            )
        elif commit.type == "feat":
            groups["Features"].append(_entry(commit.scope, commit.subject))
        elif commit.type == "fix":
            groups["Bug Fixes"].append(_entry(commit.scope, commit.subject))
        elif commit.type is not None:
            label = f"{commit.type}({commit.scope})" if commit.scope else commit.type
            groups["Other Changes"].append(_entry(label, commit.subject))
        else:
            groups["Other Changes"].append(_entry(None, commit.subject))

    out = [f"## {version}", ""]
    sections = [(title, entries) for title, entries in groups.items() if entries]
    if not sections:
        out += ["_No changes._", ""]
    for title, entries in sections:
        out += [f"### {title}", ""]
        out += [f"- {entry}" for entry in entries]
        out.append("")
    return "\n".join(out)


def _entry(label: str | None, text: str) -> str:
    return f"**{label}:** {text}" if label else text
