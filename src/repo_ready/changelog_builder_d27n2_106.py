"""Conventional Commits parser and deterministic SemVer changelog builder.

``parse_commit`` turns a full commit message (header, optional body, and
footers) into a :class:`Commit`.  ``next_version`` derives the next semantic
version from a base version and parsed commits, and ``render_release_notes``
renders grouped Markdown release notes.  ``build_release`` ties the three
together for raw commit messages.

Version bumps follow https://semver.org/ and https://www.conventionalcommits.org/:

* ``>= 1.0.0``: breaking change -> major, ``feat`` -> minor, ``fix``/``perf``
  -> patch.
* ``0.x.y`` (pre-1.0): every bump shifts down one level, so a breaking change
  -> minor and ``feat``/``fix``/``perf`` -> patch.  Leaving 0.x is a deliberate
  decision and never happens automatically.

Any other commit (including non-conventional messages) does not bump the
version and is listed under "Other Changes".
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

# ``type(scope)!: subject`` header line.
_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()]*)\))?"
    r"(?P<bang>!)?"
    r":[ \t]+(?P<subject>\S.*?)\s*$"
)
# Footer token line, e.g. ``Refs: #12``, ``Fixes #3`` or ``BREAKING CHANGE: x``.
_FOOTER_RE = re.compile(r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?::[ \t]|[ \t]#)")
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE:[ \t]*(?P<text>.*)$")
_VERSION_RE = re.compile(r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")

MAJOR = "major"
MINOR = "minor"
PATCH = "patch"
_BUMP_RANK = {PATCH: 1, MINOR: 2, MAJOR: 3}

FEATURE_TYPES = frozenset({"feat"})
FIX_TYPES = frozenset({"fix", "perf"})

BREAKING_GROUP = "Breaking Changes"
FEATURES_GROUP = "Features"
FIXES_GROUP = "Fixes"
OTHER_GROUP = "Other Changes"
# Display order of the release-note groups.
GROUP_ORDER = (BREAKING_GROUP, FEATURES_GROUP, FIXES_GROUP, OTHER_GROUP)


@dataclass(frozen=True)
class Commit:
    """One parsed commit message.

    ``type`` is lower-cased, or ``None`` for a non-conventional message whose
    ``subject`` is then its first non-blank line.  ``scope`` is ``None`` when
    absent or blank.  ``breaking`` is true for a ``!`` header marker or a
    ``BREAKING CHANGE``/``BREAKING-CHANGE`` footer, whose texts are kept in
    ``breaking_notes``.
    """

    type: str | None
    subject: str
    scope: str | None = None
    breaking: bool = False
    breaking_notes: tuple[str, ...] = ()

    @property
    def conventional(self) -> bool:
        return self.type is not None

    @property
    def group(self) -> str:
        """Return the release-note group this commit belongs to."""
        if self.breaking:
            return BREAKING_GROUP
        if self.type in FEATURE_TYPES:
            return FEATURES_GROUP
        if self.type in FIX_TYPES:
            return FIXES_GROUP
        return OTHER_GROUP


@dataclass(frozen=True)
class Release:
    """The computed next version, its bump level, and rendered notes."""

    version: str
    bump: str | None
    notes: str


def parse_commit(message: str) -> Commit:
    """Parse a full commit message into a :class:`Commit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(type=None, subject=header)
    scope = (match.group("scope") or "").strip() or None
    notes = _breaking_notes(lines[1:])
    return Commit(
        type=match.group("type").lower(),
        subject=match.group("subject"),
        scope=scope,
        breaking=bool(match.group("bang")) or bool(notes),
        breaking_notes=notes,
    )


def _breaking_notes(lines: Sequence[str]) -> tuple[str, ...]:
    """Collect ``BREAKING CHANGE`` footer texts, including continuation lines."""
    notes: list[str] = []
    current: list[str] | None = None
    for raw in lines:
        line = raw.strip()
        footer = _BREAKING_FOOTER_RE.match(line)
        if footer is not None:
            if current is not None:
                notes.append(" ".join(current))
            current = [footer.group("text")] if footer.group("text") else []
        elif current is not None and line and not _FOOTER_RE.match(line):
            current.append(line)
        elif current is not None:
            notes.append(" ".join(current))
            current = None
    if current is not None:
        notes.append(" ".join(current))
    return tuple(note for note in notes if note)


def parse_commits(messages: Iterable[str]) -> list[Commit]:
    """Parse each non-blank commit message, preserving input order."""
    return [parse_commit(message) for message in messages if message.strip()]


def determine_bump(commits: Iterable[Commit], *, pre_1_0: bool = False) -> str | None:
    """Return the highest bump level the commits require, or ``None``."""
    best: str | None = None
    for commit in commits:
        bump = _commit_bump(commit, pre_1_0)
        if bump is not None and (best is None or _BUMP_RANK[bump] > _BUMP_RANK[best]):
            best = bump
    return best


def _commit_bump(commit: Commit, pre_1_0: bool) -> str | None:
    if commit.breaking:
        return MINOR if pre_1_0 else MAJOR
    if commit.type in FEATURE_TYPES:
        return PATCH if pre_1_0 else MINOR
    if commit.type in FIX_TYPES:
        return PATCH
    return None


def parse_version(version: str) -> tuple[int, int, int]:
    """Parse ``X.Y.Z`` (optionally ``v``-prefixed) into integers."""
    match = _VERSION_RE.match(version.strip())
    if match is None:
        raise ValueError(f"invalid base version {version!r}; expected X.Y.Z")
    return int(match.group("major")), int(match.group("minor")), int(match.group("patch"))


def next_version(base_version: str, commits: Iterable[Commit]) -> str:
    """Return the next ``X.Y.Z`` version; the base is kept when nothing bumps."""
    major, minor, patch = parse_version(base_version)
    bump = determine_bump(commits, pre_1_0=major == 0)
    if bump == MAJOR:
        return f"{major + 1}.0.0"
    if bump == MINOR:
        return f"{major}.{minor + 1}.0"
    if bump == PATCH:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def render_release_notes(version: str, commits: Iterable[Commit], *, date: str | None = None) -> str:
    """Render Markdown release notes grouped in :data:`GROUP_ORDER`.

    Entries within a group are sorted by scope then text, so the output does
    not depend on commit order.  Breaking commits are listed once, under
    "Breaking Changes", using their footer notes when present.
    """
    groups: dict[str, list[str]] = {title: [] for title in GROUP_ORDER}
    for commit in commits:
        texts = commit.breaking_notes or (commit.subject,)
        groups[commit.group].extend(_entry(commit.scope, text) for text in texts)

    heading = f"## {version}" + (f" ({date})" if date else "")
    out = [heading, ""]
    for title in GROUP_ORDER:
        entries = groups[title]
        if not entries:
            continue
        out.append(f"### {title}")
        out.append("")
        out.extend(sorted(entries))
        out.append("")
    if len(out) == 2:
        out.extend(["_No changes._", ""])
    return "\n".join(out)


def _entry(scope: str | None, text: str) -> str:
    return f"- **{scope}:** {text}" if scope else f"- {text}"


def build_release(base_version: str, messages: Iterable[str], *, date: str | None = None) -> Release:
    """Parse raw commit messages and build the next version with its notes."""
    commits = parse_commits(messages)
    pre_1_0 = parse_version(base_version)[0] == 0
    version = next_version(base_version, commits)
    return Release(
        version=version,
        bump=determine_bump(commits, pre_1_0=pre_1_0),
        notes=render_release_notes(version, commits, date=date),
    )
