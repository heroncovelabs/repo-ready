"""Conventional Commits parser and deterministic SemVer changelog builder.

``parse_commit`` splits a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ specification into its type,
optional scope, subject and breaking-change markers (a ``!`` before the
colon or a ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` footer).  Messages
whose header does not match the convention are kept as non-conventional
commits so they can still be listed under "Other Changes".

``next_version`` computes the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits:

- a breaking change bumps the major version (the minor version while the
  base is ``0.x``, since pre-1.0 releases may break their API on minor bumps);
- a ``feat`` commit bumps the minor version;
- a ``fix`` or ``perf`` commit bumps the patch version;
- any other commit leaves the version unchanged.

``render_release_notes`` renders grouped Markdown release notes with the
sections ordered Breaking Changes, Features, Bug Fixes, Other Changes.
Entries inside a section are sorted, so the output does not depend on the
order of the input commits.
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
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?: (?P<subject>.*\S)\s*$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<text>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:BREAKING[ -]CHANGE|[A-Za-z0-9-]+)(?:: | #)")
_VERSION_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_PATCH_TYPES = frozenset({"fix", "perf"})
_LEVELS = ("patch", "minor", "major")


@dataclass(frozen=True)
class Commit:
    """A parsed commit message.

    ``type`` and ``scope`` are ``None`` for non-conventional commits, whose
    ``subject`` is the first line of the message.  ``breaking_note`` holds the
    text of a ``BREAKING CHANGE`` footer, if any.
    """

    subject: str
    type: str | None = None
    scope: str | None = None
    breaking: bool = False
    breaking_note: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> Commit:
    """Parse a commit message into a :class:`Commit`.

    Raises ``ValueError`` if the message is blank.
    """
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message is empty")
    header = lines[0].strip()
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(subject=header)

    scope = (match.group("scope") or "").strip() or None
    note = _breaking_footer(lines[1:])
    return Commit(
        subject=match.group("subject").strip(),
        type=match.group("type").lower(),
        scope=scope,
        breaking=bool(match.group("bang")) or note is not None,
        breaking_note=note or None,
    )


def _breaking_footer(body: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, or ``None`` if absent.

    The footer value continues over following lines until the next footer
    token or the end of the message.
    """
    for index, line in enumerate(body):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("text").strip()]
        for continuation in body[index + 1 :]:
            if _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def bump_level(commits: Iterable[Commit]) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for *commits*."""
    best = -1
    for commit in commits:
        if commit.breaking:
            best = 2
        elif commit.type == "feat":
            best = max(best, 1)
        elif commit.type in _PATCH_TYPES:
            best = max(best, 0)
    return _LEVELS[best] if best >= 0 else None


def next_version(base: str, commits: Iterable[Commit]) -> str:
    """Return the version following *base* given *commits*.

    *base* must be a plain ``MAJOR.MINOR.PATCH`` version; ``ValueError`` is
    raised otherwise.  While the major version is ``0`` a breaking change
    bumps the minor version instead of releasing ``1.0.0``.
    """
    match = _VERSION_RE.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(part) for part in match.groups())

    level = bump_level(commits)
    if level == "major" and major == 0:
        level = "minor"
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def render_release_notes(version: str, commits: Iterable[Commit]) -> str:
    """Render grouped Markdown release notes for *version*."""
    sections: dict[str, list[tuple[str, str]]] = {
        "Breaking Changes": [],
        "Features": [],
        "Bug Fixes": [],
        "Other Changes": [],
    }
    for commit in commits:
        scope = commit.scope or ""
        if commit.breaking:
            sections["Breaking Changes"].append(
                (scope, commit.breaking_note or commit.subject)
            )
        elif commit.type == "feat":
            sections["Features"].append((scope, commit.subject))
        elif commit.type == "fix":
            sections["Bug Fixes"].append((scope, commit.subject))
        else:
            sections["Other Changes"].append((scope, commit.subject))

    out = [f"## {version}", ""]
    for title, entries in sections.items():
        if not entries:
            continue
        out.extend([f"### {title}", ""])
        for scope, text in sorted(entries):
            prefix = f"**{scope}:** " if scope else ""
            out.append(f"- {prefix}{text}")
        out.append("")
    if len(out) == 2:
        out.extend(["No notable changes.", ""])
    return "\n".join(out)
