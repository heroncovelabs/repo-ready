"""Conventional Commits parser and deterministic SemVer changelog builder.

``parse_commit`` turns a commit message into a :class:`ConventionalCommit`
following the `Conventional Commits <https://www.conventionalcommits.org/>`_
header grammar ``type(scope)!: subject`` plus the ``BREAKING CHANGE:`` /
``BREAKING-CHANGE:`` footer.  Messages that do not match the grammar are kept
as non-conventional commits so nothing is silently dropped.

``next_version`` computes the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits:

- a breaking change bumps MAJOR (MINOR while the base is ``0.x``, because
  SemVer treats the minor component as the compatibility line before 1.0);
- a ``feat`` commit bumps MINOR;
- a ``fix`` or ``perf`` commit bumps PATCH;
- anything else leaves the version unchanged.

``render_release_notes`` renders grouped Markdown in a fixed section order
(breaking changes, features, fixes, other changes).  Entries inside a section
are sorted, so the output does not depend on the order of the input commits.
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
    r"(?:\((?P<scope>[^()\r\n]*)\))?"
    r"(?P<bang>!)?: (?P<subject>.*\S)\s*$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<note>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:[A-Za-z-]+|BREAKING CHANGE)(?:: | #)")
_VERSION_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_PATCH_TYPES = frozenset({"fix", "perf"})
_MAJOR, _MINOR, _PATCH = 3, 2, 1


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` is ``None`` for messages that do not follow the Conventional
    Commits header grammar; their first line is kept as ``subject``.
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


def parse_commit(message: str) -> ConventionalCommit:
    """Parse a single commit message."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    scope = match.group("scope") if match else None
    if match is None or (scope is not None and not scope.strip()):
        return ConventionalCommit(type=None, scope=None, subject=header)

    note = _breaking_footer(lines[1:])
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope is not None else None,
        subject=match.group("subject"),
        breaking=bool(match.group("bang")) or note is not None,
        breaking_note=note,
    )


def _breaking_footer(body_lines: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, including continuations."""
    for index, line in enumerate(body_lines):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("note").strip()]
        for continuation in body_lines[index + 1 :]:
            if not continuation.strip() or _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def _bump_level(commit: ConventionalCommit) -> int:
    if commit.breaking:
        return _MAJOR
    if commit.type == "feat":
        return _MINOR
    if commit.type in _PATCH_TYPES:
        return _PATCH
    return 0


def next_version(base: str, commits: Iterable[ConventionalCommit | str]) -> str:
    """Return the next version after ``base`` for the given commits.

    ``commits`` may mix parsed commits and raw messages.  ``base`` must be a
    plain ``MAJOR.MINOR.PATCH`` version; otherwise :class:`ValueError` is
    raised.
    """
    match = _VERSION_RE.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(part) for part in match.groups())

    level = max((_bump_level(_as_commit(commit)) for commit in commits), default=0)
    if major == 0 and level == _MAJOR:
        level = _MINOR

    if level == _MAJOR:
        return f"{major + 1}.0.0"
    if level == _MINOR:
        return f"{major}.{minor + 1}.0"
    if level == _PATCH:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def render_release_notes(
    version: str, commits: Iterable[ConventionalCommit | str]
) -> str:
    """Render grouped Markdown release notes for ``version``.

    Breaking commits appear only under "Breaking Changes", using their footer
    note when present.  Empty sections are omitted.
    """
    breaking: list[str] = []
    features: list[str] = []
    fixes: list[str] = []
    other: list[str] = []
    for commit in map(_as_commit, commits):
        if commit.breaking:
            breaking.append(_entry(commit, commit.breaking_note or commit.subject))
        elif commit.type == "feat":
            features.append(_entry(commit, commit.subject))
        elif commit.type == "fix":
            fixes.append(_entry(commit, commit.subject))
        else:
            other.append(_other_entry(commit))

    out = [f"## {version}", ""]
    sections = (
        ("Breaking Changes", breaking),
        ("Features", features),
        ("Bug Fixes", fixes),
        ("Other Changes", other),
    )
    for title, entries in sections:
        if entries:
            out.extend([f"### {title}", "", *sorted(entries), ""])
    if len(out) == 2:
        out.extend(["_No changes._", ""])
    return "\n".join(out)


def _as_commit(commit: ConventionalCommit | str) -> ConventionalCommit:
    return commit if isinstance(commit, ConventionalCommit) else parse_commit(commit)


def _entry(commit: ConventionalCommit, text: str) -> str:
    if commit.scope:
        return f"- **{commit.scope}:** {text}"
    return f"- {text}"


def _other_entry(commit: ConventionalCommit) -> str:
    if not commit.conventional:
        return f"- {commit.subject}"
    scope = f"({commit.scope})" if commit.scope else ""
    return f"- {commit.type}{scope}: {commit.subject}"
