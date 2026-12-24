"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` splits a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ specification into its type,
optional scope, subject and breaking-change information (either a ``!``
before the colon or a ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footer).
Messages that do not follow the convention are kept as non-conventional
commits rather than rejected.

``next_version`` derives the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commit messages:

- a breaking change bumps the major version;
- a ``feat`` commit bumps the minor version;
- a ``fix`` commit bumps the patch version;
- anything else leaves the version unchanged.

While the major version is ``0`` (pre-1.0 development) the public API is not
considered stable, so a breaking change bumps the minor version instead of
the major one; features and fixes bump as usual.

``render_release_notes`` renders grouped Markdown release notes with the
sections "Breaking Changes", "Features", "Bug Fixes" and "Other Changes", in
that order.  Empty sections are omitted and entries within a section are
sorted by scope and subject, so the output does not depend on commit order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "Commit",
    "bump_level",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<bang>!)?: (?P<subject>.*\S)\s*$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<note>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?:: | #)")
_VERSION_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")

_LEVELS = ("patch", "minor", "major")


@dataclass(frozen=True)
class Commit:
    """A parsed commit message.

    For non-conventional messages ``type`` and ``scope`` are ``None``,
    ``breaking`` is ``False`` and ``subject`` is the first line of the message.
    ``breaking_note`` holds the ``BREAKING CHANGE`` footer text, if any.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_note: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> Commit:
    """Parse a single commit message into a :class:`Commit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(type=None, scope=None, subject=header)

    note = _breaking_footer(lines[1:])
    scope = match.group("scope")
    return Commit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or note is not None,
        breaking_note=note,
    )


def _breaking_footer(body: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, including continuation lines."""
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


def bump_level(messages: Iterable[str]) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for the commits.

    This is the unadjusted level; :func:`next_version` applies pre-1.0 rules.
    """
    level = -1
    for commit in map(parse_commit, messages):
        if commit.breaking:
            return "major"
        if commit.type == "feat":
            level = max(level, _LEVELS.index("minor"))
        elif commit.type == "fix":
            level = max(level, _LEVELS.index("patch"))
    return _LEVELS[level] if level >= 0 else None


def next_version(base: str, messages: Iterable[str]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version after ``base``.

    ``base`` may carry a leading ``v``; the result never does.  Raises
    :class:`ValueError` if ``base`` is not a plain semantic version.
    """
    match = _VERSION_RE.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(match.group(name)) for name in ("major", "minor", "patch"))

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


def render_release_notes(version: str, messages: Iterable[str], date: str | None = None) -> str:
    """Render grouped Markdown release notes for ``version``."""
    sections: dict[str, list[tuple[str, str, str]]] = {
        "Breaking Changes": [],
        "Features": [],
        "Bug Fixes": [],
        "Other Changes": [],
    }
    for commit in map(parse_commit, messages):
        if not commit.subject:
            continue
        if commit.breaking:
            section, text = "Breaking Changes", _scoped(commit)
            if commit.breaking_note:
                text += f" - {commit.breaking_note}"
        elif commit.type == "feat":
            section, text = "Features", _scoped(commit)
        elif commit.type == "fix":
            section, text = "Bug Fixes", _scoped(commit)
        elif commit.conventional:
            section, text = "Other Changes", f"{commit.type}: {_scoped(commit)}"
        else:
            section, text = "Other Changes", commit.subject
        sections[section].append((commit.scope or "", commit.subject, text))

    heading = f"## {version}" + (f" - {date}" if date else "")
    lines = [heading]
    for title, entries in sections.items():
        if not entries:
            continue
        lines += ["", f"### {title}", ""]
        lines += [f"- {text}" for _, _, text in sorted(entries)]
    if len(lines) == 1:
        lines += ["", "No notable changes."]
    return "\n".join(lines) + "\n"


def _scoped(commit: Commit) -> str:
    return f"**{commit.scope}:** {commit.subject}" if commit.scope else commit.subject
