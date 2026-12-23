"""Conventional Commits parsing, SemVer next-version and release notes.

``parse_commit`` turns a raw commit message into a :class:`Commit` following
the `Conventional Commits <https://www.conventionalcommits.org/>`_ format::

    <type>[(<scope>)][!]: <subject>

    [body]

    [BREAKING CHANGE: <description>]

Messages whose header does not match are kept as non-conventional commits
(``conventional`` is ``False``) instead of being rejected.

``next_version`` computes the next semantic version from a base version and a
list of commits:

- ``1.0.0`` and later: breaking change -> major, ``feat`` -> minor,
  ``fix`` -> patch;
- ``0.y.z`` (pre-1.0, where the minor component acts as the major one):
  breaking change -> minor, ``feat`` or ``fix`` -> patch;
- any other commit (``docs``, ``chore``, non-conventional, ...) does not
  trigger a release, so the base version is returned unchanged.

``render_release_notes`` renders grouped Markdown release notes with the
sections "Breaking Changes", "Features", "Bug Fixes" and "Other Changes", in
that order.  Empty sections are omitted and entries are sorted by scope and
text, so the output does not depend on the order of the input commits.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = ["Commit", "parse_commit", "next_version", "render_release_notes"]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\s][^()]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: (?P<text>\S.*)$")
_FOOTER_TOKEN_RE = re.compile(
    r"^(?:BREAKING[ -]CHANGE|[A-Za-z][A-Za-z0-9-]*)(?:: | #)"
)
_VERSION_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_BREAKING, _FEATURES, _FIXES, _OTHER = (
    "Breaking Changes",
    "Features",
    "Bug Fixes",
    "Other Changes",
)
_SECTION_ORDER = (_BREAKING, _FEATURES, _FIXES, _OTHER)


@dataclass(frozen=True)
class Commit:
    """A parsed commit message.

    For non-conventional commits ``type`` is ``None`` and ``subject`` is the
    first line of the message.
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


def parse_commit(message: str) -> Commit:
    """Parse a commit message; raise ``ValueError`` if it is blank."""
    lines = message.strip().splitlines()
    if not lines:
        raise ValueError("commit message is empty")
    header = lines[0].strip()
    body_lines = lines[1:]
    body = "\n".join(body_lines).strip()

    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(type=None, scope=None, subject=header, body=body)

    scope = match.group("scope")
    breaking_description = _breaking_footer(body_lines)
    return Commit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or breaking_description is not None,
        breaking_description=breaking_description,
        body=body,
    )


def _breaking_footer(body_lines: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, including continuations."""
    for index, line in enumerate(body_lines):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match.group("text").strip()]
        for continuation in body_lines[index + 1 :]:
            if not continuation.strip() or _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(parts)
    return None


def next_version(base: str, commits: Iterable[str | Commit]) -> str:
    """Return the next semantic version after ``base`` for ``commits``.

    ``base`` is ``MAJOR.MINOR.PATCH`` with an optional leading ``v``; the
    result never carries the prefix.
    """
    match = _VERSION_RE.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(part) for part in match.groups())

    parsed = _parse_all(commits)
    breaking = any(commit.breaking for commit in parsed)
    feature = any(commit.type == "feat" for commit in parsed)
    fix = any(commit.type == "fix" for commit in parsed)

    if major == 0:
        if breaking:
            return f"0.{minor + 1}.0"
        if feature or fix:
            return f"0.{minor}.{patch + 1}"
    else:
        if breaking:
            return f"{major + 1}.0.0"
        if feature:
            return f"{major}.{minor + 1}.0"
        if fix:
            return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def render_release_notes(version: str, commits: Iterable[str | Commit]) -> str:
    """Render Markdown release notes for ``version`` from ``commits``.

    Breaking commits are listed only under "Breaking Changes", described by
    their ``BREAKING CHANGE`` footer when present, otherwise by the subject.
    """
    sections: dict[str, list[tuple[str, str]]] = {
        name: [] for name in _SECTION_ORDER
    }
    for commit in _parse_all(commits):
        scope = commit.scope or ""
        if commit.breaking:
            text = commit.breaking_description or commit.subject
            sections[_BREAKING].append((scope, text))
        elif commit.type == "feat":
            sections[_FEATURES].append((scope, commit.subject))
        elif commit.type == "fix":
            sections[_FIXES].append((scope, commit.subject))
        elif commit.type is None:
            sections[_OTHER].append(("", commit.subject))
        else:
            sections[_OTHER].append(("", _header(commit)))

    out = [f"## {version}", ""]
    for name in _SECTION_ORDER:
        entries = sorted(sections[name])
        if not entries:
            continue
        out.extend([f"### {name}", ""])
        out.extend(
            f"- **{scope}:** {text}" if scope else f"- {text}"
            for scope, text in entries
        )
        out.append("")
    if len(out) == 2:
        out.extend(["No notable changes.", ""])
    return "\n".join(out)


def _header(commit: Commit) -> str:
    scope = f"({commit.scope})" if commit.scope else ""
    return f"{commit.type}{scope}: {commit.subject}"


def _parse_all(commits: Iterable[str | Commit]) -> list[Commit]:
    return [c if isinstance(c, Commit) else parse_commit(c) for c in commits]
