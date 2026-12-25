"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` splits a commit message into its `Conventional Commits
<https://www.conventionalcommits.org/>`_ parts: type, optional scope, the
``!`` breaking marker, the ``BREAKING CHANGE:`` (or ``BREAKING-CHANGE:``)
footer and the subject.  Messages whose header does not follow the
``type(scope)!: subject`` grammar are kept as non-conventional commits.

``next_version`` computes the next semantic version from a base version and a
list of commit messages:

- from ``1.0.0`` on, a breaking change bumps MAJOR, a ``feat`` bumps MINOR and
  a ``fix`` or ``perf`` bumps PATCH;
- before ``1.0.0`` (``0.y.z``) the public API is not considered stable, so a
  breaking change only bumps MINOR and a ``feat``, ``fix`` or ``perf`` bumps
  PATCH;
- when no commit warrants a release the base version is returned unchanged.

``render_release_notes`` renders Markdown release notes grouped, in this
order, into breaking changes, features, bug fixes and other changes.  Entries
within a group are sorted by scope and text, so the output depends only on
the set of commits, not on their order.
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
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?: (?P<subject>.*\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<text>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9-]*|BREAKING CHANGE)(?:: | #)")
_VERSION_RE = re.compile(
    r"^(?P<prefix>v?)(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)"
    r"\.(?P<patch>0|[1-9]\d*)$"
)

_MAJOR, _MINOR, _PATCH = 3, 2, 1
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

    ``type`` and ``scope`` are ``None`` for non-conventional commits, whose
    ``subject`` is the first line of the message.  ``breaking_note`` holds
    the ``BREAKING CHANGE`` footer text, or the subject when the change is
    only marked with ``!``.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_note: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


def _breaking_footer(body_lines: list[str]) -> str | None:
    """Return the text of the first ``BREAKING CHANGE`` footer, if any.

    A footer value continues over following lines until a blank line or the
    next footer token.
    """
    for index, line in enumerate(body_lines):
        match = _BREAKING_FOOTER_RE.match(line)
        if not match:
            continue
        parts = [match.group("text").strip()]
        for continuation in body_lines[index + 1 :]:
            if not continuation.strip() or _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part) or None
    return None


def parse_commit(message: str) -> ConventionalCommit:
    """Parse one commit message; raise ``ValueError`` if it is blank."""
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message is empty")
    header = lines[0].strip()
    match = _HEADER_RE.match(header)
    if not match:
        return ConventionalCommit(type=None, scope=None, subject=header)

    subject = match.group("subject").strip()
    scope = match.group("scope")
    footer = _breaking_footer(lines[1:])
    breaking = bool(match.group("bang")) or footer is not None
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=subject,
        breaking=breaking,
        breaking_note=(footer or subject) if breaking else None,
    )


def _bump_level(commit: ConventionalCommit, stable: bool) -> int:
    if commit.breaking:
        return _MAJOR if stable else _MINOR
    if commit.type == "feat":
        return _MINOR if stable else _PATCH
    if commit.type in _PATCH_TYPES:
        return _PATCH
    return 0


def next_version(base: str, messages: Iterable[str]) -> str:
    """Return the next version after ``base`` for the given commit messages.

    ``base`` must be ``MAJOR.MINOR.PATCH`` with an optional ``v`` prefix,
    which is preserved in the result.
    """
    match = _VERSION_RE.match(base.strip())
    if not match:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (
        int(match.group(name)) for name in ("major", "minor", "patch")
    )
    stable = major > 0
    level = max(
        (_bump_level(parse_commit(message), stable) for message in messages),
        default=0,
    )
    if level == _MAJOR:
        major, minor, patch = major + 1, 0, 0
    elif level == _MINOR:
        minor, patch = minor + 1, 0
    elif level == _PATCH:
        patch += 1
    return f"{match.group('prefix')}{major}.{minor}.{patch}"


def _section_key(commit: ConventionalCommit) -> str:
    if commit.breaking:
        return "breaking"
    if commit.type in ("feat", "fix"):
        return commit.type
    return "other"


def _entry(commit: ConventionalCommit, text: str) -> str:
    if commit.scope:
        return f"- **{commit.scope}:** {text}"
    return f"- {text}"


def render_release_notes(
    version: str, messages: Iterable[str], date: str | None = None
) -> str:
    """Render grouped Markdown release notes for ``version``.

    Breaking commits are listed only under "Breaking Changes", using their
    footer text when present.  Empty sections are omitted.
    """
    grouped: dict[str, list[tuple[str, str]]] = {key: [] for key, _ in _SECTIONS}
    for message in messages:
        commit = parse_commit(message)
        key = _section_key(commit)
        text = commit.breaking_note if key == "breaking" else commit.subject
        grouped[key].append((commit.scope or "", _entry(commit, text)))

    heading = f"## {version}" + (f" - {date}" if date else "")
    blocks = [heading]
    for key, title in _SECTIONS:
        entries = sorted(grouped[key])
        if entries:
            blocks.append(f"### {title}\n\n" + "\n".join(line for _, line in entries))
    if len(blocks) == 1:
        blocks.append("No notable changes.")
    return "\n\n".join(blocks) + "\n"
