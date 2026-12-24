"""Conventional Commits parser and deterministic SemVer changelog builder.

``parse_commit`` splits a commit message into the parts defined by the
`Conventional Commits <https://www.conventionalcommits.org/>`_ spec: the
``type``, an optional ``(scope)``, a ``!`` breaking marker, the subject and a
``BREAKING CHANGE:`` (or ``BREAKING-CHANGE:``) footer.  Messages whose header
does not follow the convention are kept as non-conventional commits so they
still show up in release notes.

``next_version`` derives the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits:

- from ``1.0.0`` on, a breaking change bumps major, ``feat`` bumps minor and
  ``fix`` bumps patch;
- below ``1.0.0`` the public API is not considered stable, so every bump is
  shifted down one level: a breaking change bumps minor while ``feat`` and
  ``fix`` bump patch;
- other types and non-conventional commits do not trigger a release, so the
  base version is returned unchanged.

``render_release_notes`` produces grouped Markdown whose sections always
appear in the order Breaking Changes, Features, Bug Fixes, Other Changes.
Entries inside a section are sorted by type, scope and subject, so the output
does not depend on the order commits are supplied in.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "ConventionalCommit",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: (?P<note>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9-]*|BREAKING CHANGE)(?:: | #)")
_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_MAJOR, _MINOR, _PATCH = 3, 2, 1


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    For non-conventional messages ``conventional`` is ``False``, ``type`` and
    ``scope`` are ``None`` and ``subject`` holds the first message line.
    """

    subject: str
    type: str | None = None
    scope: str | None = None
    breaking: bool = False
    breaking_note: str | None = None
    conventional: bool = True


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a single commit message into a :class:`ConventionalCommit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return ConventionalCommit(subject=header, conventional=False)

    note = _breaking_footer(lines[1:])
    scope = (match.group("scope") or "").strip() or None
    return ConventionalCommit(
        subject=match.group("subject").strip(),
        type=match.group("type").lower(),
        scope=scope,
        breaking=match.group("bang") is not None or note is not None,
        breaking_note=note,
    )


def _breaking_footer(body: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, including continuation lines."""
    for index, line in enumerate(body):
        match = _BREAKING_FOOTER_RE.match(line.strip())
        if match is None:
            continue
        parts = [match.group("note").strip()]
        for continuation in body[index + 1 :]:
            text = continuation.strip()
            if not text or _FOOTER_TOKEN_RE.match(text):
                break
            parts.append(text)
        return " ".join(part for part in parts if part)
    return None


def _bump_level(commit: ConventionalCommit) -> int:
    if not commit.conventional:
        return 0
    if commit.breaking:
        return _MAJOR
    if commit.type == "feat":
        return _MINOR
    if commit.type == "fix":
        return _PATCH
    return 0


def next_version(base: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version after ``base``.

    ``base`` may carry a leading ``v``; the result never does.  Raises
    :class:`ValueError` if ``base`` is not a plain ``MAJOR.MINOR.PATCH``.
    """
    match = _VERSION_RE.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(match.group(name)) for name in ("major", "minor", "patch"))

    level = max((_bump_level(_as_commit(commit)) for commit in commits), default=0)
    if major == 0 and level:
        level = max(level - 1, _PATCH)

    if level == _MAJOR:
        return f"{major + 1}.0.0"
    if level == _MINOR:
        return f"{major}.{minor + 1}.0"
    if level == _PATCH:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _as_commit(commit: str | ConventionalCommit) -> ConventionalCommit:
    return commit if isinstance(commit, ConventionalCommit) else parse_commit(commit)


def _entry(commit: ConventionalCommit, *, with_type: bool = False) -> str:
    if not commit.conventional:
        return f"- {commit.subject}"
    prefix = f"{commit.type}: " if with_type else ""
    scope = f"**{commit.scope}:** " if commit.scope else ""
    return f"- {prefix}{scope}{commit.subject}"


def _sort_key(commit: ConventionalCommit) -> tuple[str, str, str]:
    return (commit.type or "", commit.scope or "", commit.subject)


def render_release_notes(version: str, commits: Iterable[str | ConventionalCommit]) -> str:
    """Render grouped Markdown release notes for ``version``.

    Breaking commits are listed only under *Breaking Changes*, followed by
    their footer note when present.  Empty sections are omitted.
    """
    parsed = sorted((_as_commit(commit) for commit in commits), key=_sort_key)

    breaking: list[str] = []
    features: list[str] = []
    fixes: list[str] = []
    other: list[str] = []
    for commit in parsed:
        if commit.breaking:
            breaking.append(_entry(commit))
            if commit.breaking_note:
                breaking.append(f"  - {commit.breaking_note}")
        elif commit.type == "feat":
            features.append(_entry(commit))
        elif commit.type == "fix":
            fixes.append(_entry(commit))
        else:
            other.append(_entry(commit, with_type=True))

    lines = [f"## {version}"]
    sections = (
        ("Breaking Changes", breaking),
        ("Features", features),
        ("Bug Fixes", fixes),
        ("Other Changes", other),
    )
    for title, entries in sections:
        if entries:
            lines.extend(["", f"### {title}", "", *entries])
    if len(lines) == 1:
        lines.extend(["", "_No changes._"])
    return "\n".join(lines) + "\n"
