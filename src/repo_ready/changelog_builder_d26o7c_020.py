"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` splits a commit message following the `Conventional Commits
<https://www.conventionalcommits.org/>`_ specification into its type, optional
scope, breaking marker (``!`` in the header or a ``BREAKING CHANGE:`` /
``BREAKING-CHANGE:`` footer) and subject.  Messages that do not follow the
convention are still returned, flagged with ``conventional=False``.

``next_version`` computes the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits:

- a breaking change bumps the major version;
- a ``feat`` commit bumps the minor version;
- a ``fix`` or ``perf`` commit bumps the patch version;
- anything else leaves the version unchanged.

Before 1.0.0 the public API is not considered stable, so every bump shifts
down one level: breaking changes bump the minor version and features and
fixes bump the patch version.

``render_release_notes`` renders grouped Markdown release notes with sections
in a fixed order (breaking changes, features, bug fixes, other changes) and
entries sorted within each section, so the output does not depend on the
order of the input commits.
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
    r"(?P<bang>!)?: (?P<subject>.*\S)\s*$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<value>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:[A-Za-z-]+: |[A-Za-z-]+ #|BREAKING CHANGE: )")
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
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

    ``type`` and ``scope`` are ``None`` for non-conventional messages, whose
    ``subject`` is simply the first line of the message.
    ``breaking_description`` holds the ``BREAKING CHANGE`` footer text, if any.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_description: str | None = None
    body: str = ""

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a commit message into a :class:`ConventionalCommit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    rest = lines[1:]
    body = "\n".join(rest).strip()

    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(type=None, scope=None, subject=header, body=body)

    scope = match.group("scope")
    breaking_description = _breaking_footer(rest)
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or breaking_description is not None,
        breaking_description=breaking_description,
        body=body,
    )


def _breaking_footer(lines: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer value, including continuations."""
    parts: list[str] | None = None
    for line in lines:
        if parts is None:
            footer = _BREAKING_FOOTER_RE.match(line)
            if footer is not None:
                parts = [footer.group("value").strip()]
        elif _FOOTER_TOKEN_RE.match(line):
            break
        else:
            parts.append(line.strip())
    if parts is None:
        return None
    return " ".join(part for part in parts if part)


def _coerce(commits: Iterable[str | ConventionalCommit]) -> list[ConventionalCommit]:
    return [
        commit if isinstance(commit, ConventionalCommit) else parse_commit(commit)
        for commit in commits
    ]


def _bump_level(commit: ConventionalCommit) -> int:
    if not commit.conventional:
        return 0
    if commit.breaking:
        return _MAJOR
    if commit.type == "feat":
        return _MINOR
    if commit.type in _PATCH_TYPES:
        return _PATCH
    return 0


def next_version(base: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Return the next version after ``base`` implied by ``commits``.

    ``base`` must be ``MAJOR.MINOR.PATCH``, optionally prefixed with ``v``;
    the result never carries the prefix.  Raises :class:`ValueError` for any
    other version format.
    """
    match = _VERSION_RE.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (
        int(match.group(name)) for name in ("major", "minor", "patch")
    )

    level = max((_bump_level(commit) for commit in _coerce(commits)), default=0)
    if major == 0 and level:
        level = max(level - 1, _PATCH)

    if level == _MAJOR:
        return f"{major + 1}.0.0"
    if level == _MINOR:
        return f"{major}.{minor + 1}.0"
    if level == _PATCH:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _section(commit: ConventionalCommit) -> str:
    if commit.breaking:
        return "breaking"
    if commit.type in ("feat", "fix"):
        return commit.type
    return "other"


def _entry(commit: ConventionalCommit, section: str) -> tuple[str, str, str]:
    """Return ``(scope, text, line)`` for one bullet; the first two sort it."""
    text = commit.subject
    if section == "breaking" and commit.breaking_description:
        text = commit.breaking_description
    scope = commit.scope or ""
    prefix = f"**{scope}:** " if scope else ""
    return scope, text, f"- {prefix}{text}"


def render_release_notes(
    version: str,
    commits: Iterable[str | ConventionalCommit],
    date: str | None = None,
) -> str:
    """Render grouped Markdown release notes for ``version``.

    Each commit is listed once: breaking commits under "Breaking Changes"
    (using the footer description when present), ``feat`` and ``fix`` under
    their own sections, and everything else, including non-conventional
    messages, under "Other Changes".  Empty sections are omitted and entries
    are sorted by scope (unscoped first) and then text.
    """
    grouped: dict[str, list[tuple[str, str, str]]] = {
        key: [] for key, _ in _SECTIONS
    }
    for commit in _coerce(commits):
        if not commit.subject:
            continue
        section = _section(commit)
        grouped[section].append(_entry(commit, section))

    heading = f"## {version}" + (f" - {date}" if date else "")
    lines = [heading]
    for key, title in _SECTIONS:
        entries = sorted(grouped[key])
        if not entries:
            continue
        lines.extend(["", f"### {title}", ""])
        lines.extend(line for _, _, line in entries)
    return "\n".join(lines) + "\n"
