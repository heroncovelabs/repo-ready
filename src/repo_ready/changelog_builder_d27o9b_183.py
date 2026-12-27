"""Parse Conventional Commits and build SemVer release notes.

Pure standard library.  :func:`parse_commit` turns a raw commit message into a
:class:`ConventionalCommit`.  :func:`next_version` computes the next
``MAJOR.MINOR.PATCH`` version from a base version and a commit list, and
:func:`render_release_notes` renders grouped Markdown release notes.

Bump rules:

- A breaking change (``!`` after the type/scope or a ``BREAKING CHANGE:`` /
  ``BREAKING-CHANGE:`` footer) bumps the major version, or the minor version
  while the base is ``0.x`` (pre-1.0 minor releases may break the API).
- A ``feat`` bumps the minor version.
- A ``fix`` bumps the patch version.
- Any other type, and any non-conventional message, leaves the version as is.

Release notes list sections in :data:`SECTIONS` order and omit empty ones.
Entries within a section are sorted by scope then subject, so the same set of
commits always renders the same Markdown regardless of input order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "SECTIONS",
    "ConventionalCommit",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

#: Release note section titles, in render order.
BREAKING_SECTION = "Breaking Changes"
FEATURES_SECTION = "Features"
FIXES_SECTION = "Bug Fixes"
OTHER_SECTION = "Other Changes"
SECTIONS: tuple[str, ...] = (BREAKING_SECTION, FEATURES_SECTION, FIXES_SECTION, OTHER_SECTION)

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<note>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:[A-Za-z][\w-]*: |[A-Za-z][\w-]* #|BREAKING CHANGE: )")
_VERSION_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` is ``None`` (and ``conventional`` is ``False``) when the header
    does not follow the Conventional Commits format; ``subject`` then holds
    the header line verbatim.  ``breaking_note`` holds the text of a
    ``BREAKING CHANGE`` footer, or ``None`` when there is none.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_note: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> ConventionalCommit:
    """Parse one commit ``message`` into a :class:`ConventionalCommit`."""
    if not isinstance(message, str):
        raise TypeError("commit message must be a string")
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(type=None, scope=None, subject=header)

    note = _breaking_note(lines[1:])
    scope = match.group("scope")
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or note is not None,
        breaking_note=note or None,
    )


def _breaking_note(body: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text in ``body``, if any.

    The note continues over following lines until a blank line or another
    footer token.  An empty note is returned as ``""``.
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


def _coerce(commits: Iterable[str | ConventionalCommit]) -> list[ConventionalCommit]:
    return [c if isinstance(c, ConventionalCommit) else parse_commit(c) for c in commits]


def next_version(base: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Return the version following ``base`` after releasing ``commits``.

    ``base`` must be a plain ``MAJOR.MINOR.PATCH`` version; anything else
    raises :class:`ValueError`.  ``commits`` may be raw messages or parsed
    :class:`ConventionalCommit` objects.
    """
    match = _VERSION_RE.match(base) if isinstance(base, str) else None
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
    if any(c.type == "fix" for c in parsed):
        return f"{major}.{minor}.{patch + 1}"
    return base


def _section(commit: ConventionalCommit) -> str:
    if commit.breaking:
        return BREAKING_SECTION
    if commit.type == "feat":
        return FEATURES_SECTION
    if commit.type == "fix":
        return FIXES_SECTION
    return OTHER_SECTION


def _entry(commit: ConventionalCommit) -> str:
    text = commit.subject
    if commit.scope:
        text = f"**{commit.scope}:** {text}"
    if commit.breaking_note:
        text = f"{text} ({commit.breaking_note})"
    return f"- {text}"


def render_release_notes(version: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Render Markdown release notes for ``version`` from ``commits``."""
    grouped: dict[str, list[ConventionalCommit]] = {title: [] for title in SECTIONS}
    for commit in _coerce(commits):
        if commit.subject:
            grouped[_section(commit)].append(commit)

    lines = [f"## {version}"]
    for title in SECTIONS:
        entries = sorted(grouped[title], key=lambda c: (c.scope or "", c.subject, c.breaking_note or ""))
        if not entries:
            continue
        lines += ["", f"### {title}", ""]
        lines += [_entry(commit) for commit in entries]
    if len(lines) == 1:
        lines += ["", "No notable changes."]
    return "\n".join(lines) + "\n"
