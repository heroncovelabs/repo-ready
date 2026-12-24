"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` turns a commit message into a :class:`Commit` following the
`Conventional Commits <https://www.conventionalcommits.org/>`_ header grammar
``type(scope)!: subject``.  A change is breaking when the header carries ``!``
or the body contains a ``BREAKING CHANGE:`` (or ``BREAKING-CHANGE:``) footer.
Messages that do not match the grammar are kept as non-conventional commits
whose subject is the first line; they are never treated as breaking.

``next_version`` computes the next ``MAJOR.MINOR.PATCH`` version:

- from ``1.0.0`` on: breaking -> major, ``feat`` -> minor, ``fix`` -> patch;
- below ``1.0.0`` (0.x): breaking -> minor, ``feat``/``fix`` -> patch, so a
  pre-1.0 project never jumps to ``1.0.0`` on its own;
- any other commit type does not trigger a release (version is unchanged).

``render_release_notes`` renders grouped Markdown with sections in the fixed
order Breaking Changes, Features, Bug Fixes, Other Changes.  Each commit is
listed once, in the first section that applies, and entries within a section
are sorted, so the output does not depend on the order of the input commits.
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
    r"(?P<bang>!)?: [ \t]*(?P<subject>\S.*?)[ \t]*$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE:[ \t]*(?P<note>.*?)[ \t]*$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:[A-Za-z][A-Za-z-]*|BREAKING CHANGE)(?:: | #)")
_VERSION_RE = re.compile(
    r"^(?P<prefix>v?)(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_LEVELS = ("patch", "minor", "major")
_SECTIONS = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class Commit:
    """A parsed commit message.

    ``type`` and ``scope`` are ``None`` for non-conventional commits.
    ``breaking_note`` holds the ``BREAKING CHANGE`` footer text, if any.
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
    """Parse a commit message into a :class:`Commit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(subject=header)

    scope = (match.group("scope") or "").strip() or None
    note = _breaking_note(lines[1:])
    return Commit(
        subject=match.group("subject"),
        type=match.group("type").lower(),
        scope=scope,
        breaking=match.group("bang") is not None or note is not None,
        breaking_note=note or None,
    )


def _breaking_note(body: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, or ``None`` if absent.

    The footer value continues on following lines until a blank line or the
    next footer token.  An empty string means the footer has no text.
    """
    for index, line in enumerate(body):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("note")] if match.group("note") else []
        for continuation in body[index + 1 :]:
            if not continuation.strip() or _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(parts)
    return None


def _coerce(commits: Iterable[str | Commit]) -> list[Commit]:
    return [c if isinstance(c, Commit) else parse_commit(c) for c in commits]


def bump_level(commits: Iterable[str | Commit]) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` (no release).

    This is the SemVer level for a 1.x+ project; :func:`next_version` adjusts
    it for 0.x versions.
    """
    best = -1
    for commit in _coerce(commits):
        if commit.breaking:
            best = max(best, 2)
        elif commit.type == "feat":
            best = max(best, 1)
        elif commit.type == "fix":
            best = max(best, 0)
    return _LEVELS[best] if best >= 0 else None


def next_version(base_version: str, commits: Iterable[str | Commit]) -> str:
    """Return the version following ``base_version`` for ``commits``.

    ``base_version`` must be ``MAJOR.MINOR.PATCH`` with an optional leading
    ``v``, which is preserved.  Raises :class:`ValueError` otherwise.
    """
    match = _VERSION_RE.match(base_version.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base_version!r}")
    prefix = match.group("prefix")
    major, minor, patch = (int(match.group(k)) for k in ("major", "minor", "patch"))

    level = bump_level(commits)
    if major == 0 and level is not None:
        level = "minor" if level == "major" else "patch"

    if level == "major":
        major, minor, patch = major + 1, 0, 0
    elif level == "minor":
        minor, patch = minor + 1, 0
    elif level == "patch":
        patch += 1
    return f"{prefix}{major}.{minor}.{patch}"


def _section(commit: Commit) -> str:
    if commit.breaking:
        return "breaking"
    if commit.type in ("feat", "fix"):
        return commit.type
    return "other"


def _entry(commit: Commit, section: str) -> str:
    if section == "other" and commit.type is not None:
        label = f"{commit.type}({commit.scope})" if commit.scope else commit.type
    else:
        label = commit.scope
    text = commit.subject
    if section == "breaking" and commit.breaking_note:
        text = f"{text} — {commit.breaking_note}"
    return f"- **{label}:** {text}" if label else f"- {text}"


def render_release_notes(version: str, commits: Iterable[str | Commit]) -> str:
    """Render grouped Markdown release notes for ``version``."""
    grouped: dict[str, list[str]] = {key: [] for key, _ in _SECTIONS}
    for commit in _coerce(commits):
        section = _section(commit)
        grouped[section].append(_entry(commit, section))

    lines = [f"## {version}"]
    for key, title in _SECTIONS:
        if grouped[key]:
            lines += ["", f"### {title}", ""]
            lines += sorted(grouped[key])
    if len(lines) == 1:
        lines += ["", "No notable changes."]
    return "\n".join(lines) + "\n"
