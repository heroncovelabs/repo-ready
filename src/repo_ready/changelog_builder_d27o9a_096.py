"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` splits a commit message into its `Conventional Commits
<https://www.conventionalcommits.org/>`_ parts: type, optional scope, the
``!`` breaking marker, the subject and any ``BREAKING CHANGE:`` (or
``BREAKING-CHANGE:``) footer.  Messages whose header does not follow the
convention are still returned, flagged with ``conventional=False``.

``next_version`` derives the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits:

- from ``1.0.0`` on, a breaking change bumps major, ``feat`` bumps minor and
  ``fix`` bumps patch;
- before ``1.0.0`` (``0.x.y``) the public API is unstable, so a breaking
  change bumps minor and both ``feat`` and ``fix`` bump patch;
- any other commit (including non-conventional ones) does not trigger a
  release, so the base version is returned unchanged.

``render_release_notes`` produces Markdown grouped into Breaking Changes,
Features, Bug Fixes and Other Changes, in that order.  Within a group entries
are sorted by scope (unscoped first) and then by text, so the output depends
only on the set of commits, not on their order.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

__all__ = ["Commit", "next_version", "parse_commit", "render_release_notes"]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*)$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<note>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9-]*|BREAKING CHANGE)(?:: | #)")
_VERSION_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")

_MAJOR, _MINOR, _PATCH = 3, 2, 1


@dataclass(frozen=True)
class Commit:
    """A parsed commit message.

    ``type`` and ``scope`` are ``None`` for non-conventional commits, whose
    ``subject`` is the first line of the message.  ``breaking_note`` holds the
    ``BREAKING CHANGE`` footer text when one is present.
    """

    header: str
    subject: str
    type: str | None = None
    scope: str | None = None
    breaking: bool = False
    breaking_note: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> Commit:
    """Parse a single commit message into a :class:`Commit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(header=header, subject=header)

    breaking_note = _breaking_footer(lines[1:])
    return Commit(
        header=header,
        subject=match["subject"].strip(),
        type=match["type"].lower(),
        scope=match["scope"].strip() if match["scope"] else None,
        breaking=bool(match["bang"]) or breaking_note is not None,
        breaking_note=breaking_note,
    )


def _breaking_footer(body_lines: list[str]) -> str | None:
    """Return the ``BREAKING CHANGE`` footer text, joining continuation lines."""
    for index, line in enumerate(body_lines):
        match = _BREAKING_FOOTER_RE.match(line)
        if match is None:
            continue
        parts = [match["note"].strip()]
        for continuation in body_lines[index + 1 :]:
            if _FOOTER_TOKEN_RE.match(continuation):
                break
            parts.append(continuation.strip())
        return " ".join(part for part in parts if part)
    return None


def _as_commits(commits: Iterable[str | Commit]) -> list[Commit]:
    return [c if isinstance(c, Commit) else parse_commit(c) for c in commits]


def _bump_level(commit: Commit, *, pre_1_0: bool) -> int:
    if commit.breaking:
        return _MINOR if pre_1_0 else _MAJOR
    if commit.type == "feat":
        return _PATCH if pre_1_0 else _MINOR
    if commit.type == "fix":
        return _PATCH
    return 0


def next_version(base: str, commits: Iterable[str | Commit]) -> str:
    """Return the next ``MAJOR.MINOR.PATCH`` version after ``base``.

    ``base`` may carry a leading ``v``; the result never does.  Raises
    :class:`ValueError` if ``base`` is not a plain ``MAJOR.MINOR.PATCH``.
    """
    match = _VERSION_RE.match(base.strip().removeprefix("v"))
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(part) for part in match.groups())

    pre_1_0 = major == 0
    level = max(
        (_bump_level(c, pre_1_0=pre_1_0) for c in _as_commits(commits)), default=0
    )
    if level == _MAJOR:
        return f"{major + 1}.0.0"
    if level == _MINOR:
        return f"{major}.{minor + 1}.0"
    if level == _PATCH:
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def _entry(commit: Commit, text: str) -> tuple[tuple[bool, str, str], str]:
    """Return a sort key and the Markdown bullet for ``commit``."""
    scope = commit.scope or ""
    prefix = f"**{scope}:** " if scope else ""
    return (bool(scope), scope, text), f"- {prefix}{text}"


def render_release_notes(version: str, commits: Iterable[str | Commit]) -> str:
    """Render grouped Markdown release notes for ``version``.

    Each commit appears exactly once: breaking commits under Breaking Changes
    (described by their footer note when present), otherwise under Features,
    Bug Fixes or Other Changes.  Other Changes lists the commit header as
    written.  Empty groups are omitted and empty messages are skipped.
    """
    groups: dict[str, list[tuple[tuple[bool, str, str], str]]] = {
        "⚠ BREAKING CHANGES": [],
        "Features": [],
        "Bug Fixes": [],
        "Other Changes": [],
    }
    for commit in _as_commits(commits):
        if not commit.header:
            continue
        if commit.breaking:
            groups["⚠ BREAKING CHANGES"].append(
                _entry(commit, commit.breaking_note or commit.subject)
            )
        elif commit.type == "feat":
            groups["Features"].append(_entry(commit, commit.subject))
        elif commit.type == "fix":
            groups["Bug Fixes"].append(_entry(commit, commit.subject))
        else:
            groups["Other Changes"].append(
                ((False, "", commit.header), f"- {commit.header}")
            )

    lines = [f"## {version}"]
    for title, entries in groups.items():
        if not entries:
            continue
        lines += ["", f"### {title}", ""]
        lines += [bullet for _, bullet in sorted(entries)]
    if len(lines) == 1:
        lines += ["", "No notable changes."]
    return "\n".join(lines) + "\n"
