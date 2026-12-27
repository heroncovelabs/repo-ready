"""Conventional Commits parsing and deterministic SemVer release notes.

- :func:`parse_commit` parses one commit message into a
  :class:`ConventionalCommit` (type, optional scope, ``!`` breaking marker,
  ``BREAKING CHANGE`` footers, subject, body and footers).  Messages that do
  not follow the convention return ``None``.
- :func:`next_version` computes the next SemVer version from a base version
  and a list of commit messages.  Pre-1.0 (``0.x``) projects follow the
  usual 0.x rules: a breaking change bumps the minor version and features or
  fixes bump the patch version.  When no commit warrants a release the base
  version is returned unchanged.
- :func:`render_release_notes` renders grouped Markdown release notes with
  sections ordered as breaking changes, features, fixes and other changes.

Everything is pure and deterministic: no clock, no I/O, and entries inside a
section are sorted, so the output does not depend on the order of the input.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

__all__ = [
    "ConventionalCommit",
    "parse_commit",
    "next_version",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?"
    r": (?P<description>\S.*)$"
)
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)"
    r"(?::[ \t]*| #[ \t]*)(?P<value>.*)$"
)
_BREAKING_TOKENS = ("BREAKING CHANGE", "BREAKING-CHANGE")
_SEMVER_CORE_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

# Commit types that trigger a release bump, and the section they belong to.
_FEATURE_TYPES = frozenset({"feat"})
_FIX_TYPES = frozenset({"fix", "perf"})


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed Conventional Commit message."""

    type: str
    scope: str | None
    description: str
    breaking: bool
    body: str = ""
    footers: tuple[tuple[str, str], ...] = ()
    breaking_notes: tuple[str, ...] = field(default=())
    raw: str = ""


def parse_commit(message: str) -> ConventionalCommit | None:
    """Parse a commit message in the Conventional Commits format.

    Returns ``None`` when the subject line is not ``type(scope)!: description``.
    The type is normalised to lower case.  A commit is breaking when its
    header has ``!`` before the colon or when a footer token is
    ``BREAKING CHANGE`` or ``BREAKING-CHANGE``.
    """
    if not isinstance(message, str):
        raise TypeError("commit message must be a string")
    text = message.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    if not text.strip():
        return None
    lines = text.split("\n")
    header = lines[0].rstrip()
    match = _HEADER_RE.match(header)
    if match is None:
        return None

    scope = match.group("scope")
    if scope is not None:
        scope = scope.strip() or None

    # Keep leading blank lines: a footer must be preceded by a blank line.
    body_lines = lines[1:]
    while body_lines and not body_lines[-1].strip():
        body_lines.pop()

    footers: list[tuple[str, str]] = []
    breaking_notes: list[str] = []
    body_paragraphs: list[str] = []
    # Footers form the final block of the message; find where it starts.
    footer_start = _find_footer_start(body_lines)
    if footer_start is None:
        body_paragraphs = body_lines
    else:
        body_paragraphs = body_lines[:footer_start]
        for line in body_lines[footer_start:]:
            footer_match = _FOOTER_RE.match(line)
            if footer_match and not line[:1].isspace():
                token = footer_match.group("token")
                value = footer_match.group("value").strip()
                name = "BREAKING CHANGE" if token in _BREAKING_TOKENS else token
                footers.append((name, value))
                if token in _BREAKING_TOKENS:
                    breaking_notes.append(value)
            elif footers and line.strip():
                # Continuation of the previous footer value.
                prev_token, prev_value = footers[-1]
                footers[-1] = (prev_token, f"{prev_value}\n{line.strip()}")
                if prev_token == "BREAKING CHANGE":
                    breaking_notes[-1] = f"{breaking_notes[-1]}\n{line.strip()}"

    while body_paragraphs and not body_paragraphs[-1].strip():
        body_paragraphs.pop()
    body = "\n".join(body_paragraphs).strip("\n")

    breaking = match.group("bang") is not None or bool(breaking_notes)
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope,
        description=match.group("description").strip(),
        breaking=breaking,
        body=body,
        footers=tuple(footers),
        breaking_notes=tuple(breaking_notes),
        raw=message,
    )


def _find_footer_start(body_lines: list[str]) -> int | None:
    """Return the index of the first line of the trailing footer block.

    The footer block starts after a blank line at the first line that looks
    like a footer (``Token: value``, ``Token #value`` or ``BREAKING CHANGE:``)
    and that is followed only by footers and their continuation lines.
    """
    for index, line in enumerate(body_lines):
        if index == 0 or body_lines[index - 1].strip():
            continue
        if not _FOOTER_RE.match(line):
            continue
        if all(
            not rest.strip() or rest[:1].isspace() or _FOOTER_RE.match(rest)
            for rest in body_lines[index:]
        ):
            return index
    return None


def _parse_semver_core(version: str) -> tuple[int, int, int]:
    match = _SEMVER_CORE_RE.match(version.strip())
    if match is None:
        raise ValueError(f"invalid base version: {version!r}")
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


def next_version(base_version: str, commit_messages: list[str] | tuple[str, ...]) -> str:
    """Return the next SemVer version for ``base_version`` and the commits.

    ``base_version`` must be ``MAJOR.MINOR.PATCH`` (optionally ``v``-prefixed).
    Rules for a stable (``>= 1.0.0``) base:

    - breaking change -> major bump (minor and patch reset);
    - ``feat`` -> minor bump (patch reset);
    - ``fix`` / ``perf`` -> patch bump.

    Rules for a pre-1.0 (``0.x.y``) base:

    - breaking change -> minor bump (patch reset), never a major bump;
    - ``feat``, ``fix`` and ``perf`` -> patch bump.

    Other commit types and non-conventional messages do not trigger a bump.
    If nothing triggers a bump the core version is returned unchanged.
    """
    major, minor, patch = _parse_semver_core(base_version)
    commits = [parse_commit(message) for message in commit_messages]
    breaking = any(c is not None and c.breaking for c in commits)
    feature = any(c is not None and c.type in _FEATURE_TYPES for c in commits)
    fix = any(c is not None and c.type in _FIX_TYPES for c in commits)

    if major == 0:
        if breaking:
            return f"0.{minor + 1}.0"
        if feature or fix:
            return f"0.{minor}.{patch + 1}"
        return f"0.{minor}.{patch}"

    if breaking:
        return f"{major + 1}.0.0"
    if feature:
        return f"{major}.{minor + 1}.0"
    if fix:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _format_entry(commit: ConventionalCommit) -> str:
    text = commit.description
    if commit.scope:
        text = f"**{commit.scope}**: {text}"
    lines = [f"- {text}"]
    for note in commit.breaking_notes:
        first, *rest = note.split("\n")
        lines.append(f"  - {first}")
        lines.extend(f"    {continued}" for continued in rest)
    return "\n".join(lines)


def _format_fallback(message: str) -> str:
    subject = message.replace("\r\n", "\n").strip().split("\n", 1)[0].strip()
    return f"- {subject}" if subject else ""


def render_release_notes(version: str, commit_messages: list[str] | tuple[str, ...]) -> str:
    """Render grouped Markdown release notes for ``version``.

    Sections, in order: ``### Breaking changes``, ``### Features``,
    ``### Fixes`` and ``### Other changes``.  Conventional commits are placed
    in the first section that applies: a breaking commit is listed as
    breaking even when it is a ``feat`` or ``fix``.  Non-conventional
    messages and other types go under *Other changes* using their subject
    line.  Entries are sorted by scope, description and raw message, and a
    section without entries is omitted.  The output always ends with a single
    newline.
    """
    breaking: list[tuple[str, str, str]] = []
    features: list[tuple[str, str, str]] = []
    fixes: list[tuple[str, str, str]] = []
    other: list[tuple[str, str, str]] = []

    for message in commit_messages:
        commit = parse_commit(message)
        if commit is None:
            fallback = _format_fallback(message)
            if fallback:
                other.append(("", fallback, message))
            continue
        entry = (commit.scope or "", _format_entry(commit), message)
        if commit.breaking:
            breaking.append(entry)
        elif commit.type in _FEATURE_TYPES:
            features.append(entry)
        elif commit.type in _FIX_TYPES:
            fixes.append(entry)
        else:
            other.append(entry)

    sections = [
        ("Breaking changes", breaking),
        ("Features", features),
        ("Fixes", fixes),
        ("Other changes", other),
    ]
    out = [f"## {version}", ""]
    for title, entries in sections:
        if not entries:
            continue
        out.append(f"### {title}")
        out.append("")
        for _, rendered, _ in sorted(entries):
            out.append(rendered)
        out.append("")
    return "\n".join(out).rstrip("\n") + "\n"
