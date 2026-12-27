"""Build SemVer bumps and Markdown release notes from Conventional Commits.

Pure standard library.

- :func:`parse_commit` splits a commit message into a :class:`ParsedCommit`
  (type, optional scope, ``!`` marker, ``BREAKING CHANGE`` footer, subject).
  Messages whose header is not ``type(scope)!: subject`` are kept as
  non-conventional commits rather than rejected.
- :func:`next_version` computes the next ``MAJOR.MINOR.PATCH`` version from a
  base version and commit messages.  From ``1.0.0`` on, a breaking change bumps
  major, ``feat`` bumps minor and ``fix``/``perf`` bump patch.  Before ``1.0.0``
  every bump shifts down one level: a breaking change bumps minor and
  ``feat``/``fix``/``perf`` bump patch, so ``0.x`` never auto-promotes to
  ``1.0.0``.  Other commits do not trigger a release and leave the version
  unchanged.
- :func:`render_release_notes` renders grouped Markdown sections in
  :data:`SECTIONS` order, omitting empty ones.  Entries inside a section are
  sorted by scope then subject, so the output does not depend on commit order.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

__all__ = [
    "BREAKING",
    "FEATURES",
    "FIXES",
    "MAJOR",
    "MINOR",
    "OTHER",
    "PATCH",
    "SECTIONS",
    "ParsedCommit",
    "bump_level",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

#: Bump levels, from most to least significant.
MAJOR = "major"
MINOR = "minor"
PATCH = "patch"

#: Release note sections, in render order.
BREAKING = "Breaking Changes"
FEATURES = "Features"
FIXES = "Bug Fixes"
OTHER = "Other Changes"
SECTIONS: tuple[str, ...] = (BREAKING, FEATURES, FIXES, OTHER)

_PATCH_TYPES = frozenset({"fix", "perf"})

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<bang>!)?"
    r": (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: (?P<note>\S.*)$")
_VERSION_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")


@dataclass(frozen=True)
class ParsedCommit:
    """One commit message split into its Conventional Commit parts.

    ``type`` is ``None`` for non-conventional messages, whose ``subject`` is
    the first line verbatim.  ``breaking_note`` holds the ``BREAKING CHANGE``
    footer text when present.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_note: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> ParsedCommit:
    """Parse ``message`` into a :class:`ParsedCommit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return ParsedCommit(type=None, scope=None, subject=header)

    breaking_note = None
    for line in lines[1:]:
        footer = _BREAKING_FOOTER_RE.match(line.strip())
        if footer is not None:
            breaking_note = footer.group("note").strip()
            break

    scope = match.group("scope")
    return ParsedCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope is not None else None,
        subject=match.group("subject").strip(),
        breaking=match.group("bang") is not None or breaking_note is not None,
        breaking_note=breaking_note,
    )


def bump_level(messages: Sequence[str]) -> str | None:
    """Return the bump ``messages`` require under post-1.0 rules, or ``None``."""
    commits = [parse_commit(message) for message in messages]
    if any(commit.breaking for commit in commits):
        return MAJOR
    if any(commit.type == "feat" for commit in commits):
        return MINOR
    if any(commit.type in _PATCH_TYPES for commit in commits):
        return PATCH
    return None


def next_version(base: str, messages: Sequence[str]) -> str:
    """Return the version following ``base`` after ``messages``.

    Raises :class:`ValueError` when ``base`` is not ``MAJOR.MINOR.PATCH``.
    """
    match = _VERSION_RE.match(base)
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(part) for part in match.groups())

    level = bump_level(messages)
    if major == 0:
        level = {MAJOR: MINOR, MINOR: PATCH}.get(level, level)

    if level == MAJOR:
        return f"{major + 1}.0.0"
    if level == MINOR:
        return f"{major}.{minor + 1}.0"
    if level == PATCH:
        return f"{major}.{minor}.{patch + 1}"
    return base


def _section(commit: ParsedCommit) -> str:
    if commit.breaking:
        return BREAKING
    if commit.type == "feat":
        return FEATURES
    if commit.type == "fix":
        return FIXES
    return OTHER


def _entry(commit: ParsedCommit) -> str:
    text = commit.subject
    if commit.breaking_note is not None and commit.breaking_note != text:
        text = f"{text}: {commit.breaking_note}"
    if commit.scope is not None:
        return f"- **{commit.scope}:** {text}"
    return f"- {text}"


def render_release_notes(version: str, messages: Sequence[str]) -> str:
    """Render Markdown release notes for ``version`` from ``messages``."""
    grouped: dict[str, list[ParsedCommit]] = {section: [] for section in SECTIONS}
    for message in messages:
        commit = parse_commit(message)
        if commit.subject:
            grouped[_section(commit)].append(commit)

    lines = [f"## {version}"]
    for section in SECTIONS:
        commits = sorted(
            grouped[section],
            key=lambda c: (c.scope or "", c.subject, c.breaking_note or ""),
        )
        if not commits:
            continue
        lines.extend(["", f"### {section}", ""])
        lines.extend(_entry(commit) for commit in commits)
    if len(lines) == 1:
        lines.extend(["", "_No changes._"])
    return "\n".join(lines) + "\n"
