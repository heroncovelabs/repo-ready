"""Conventional Commits parsing, SemVer next-version and release notes.

``parse_commit`` turns a commit message into a :class:`ConventionalCommit`
following the `Conventional Commits 1.0.0
<https://www.conventionalcommits.org/en/v1.0.0/>`_ grammar::

    <type>[(<scope>)][!]: <subject>

    [body]

    [BREAKING CHANGE: <description>]

Messages that do not match the header grammar are not conventional and
``parse_commit`` returns ``None`` for them.

``next_version`` derives the next semantic version from a base version and a
list of commit messages:

- ``>= 1.0.0``: breaking change -> major, ``feat`` -> minor, ``fix``/``perf``
  -> patch;
- ``0.y.z`` (pre-1.0, where the minor number acts as the major one):
  breaking change -> minor, ``feat``/``fix``/``perf`` -> patch.

Any other commit (``docs``, ``chore``, non-conventional, ...) does not bump
the version, so the base version is returned unchanged when nothing
releasable happened.

``render_release_notes`` renders grouped Markdown release notes with the
sections "Breaking Changes", "Features", "Bug Fixes" and "Other Changes", in
that order.  Empty sections are omitted and entries inside a section are
sorted by scope and text, so the output only depends on the set of commits,
not on their order.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "ConventionalCommit",
    "bump_level",
    "next_version",
    "parse_commit",
    "render_release_notes",
]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]*[^()\s][^()\r\n]*)\))?"
    r"(?P<bang>!)?: (?P<subject>\S.*?)\s*$"
)
_BREAKING_FOOTER_RE = re.compile(r"^BREAKING[ -]CHANGE: ?(?P<text>.*)$")
_FOOTER_TOKEN_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9-]*: |[A-Za-z][A-Za-z0-9-]* #)")
_SEMVER_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_FEATURE_TYPES = frozenset({"feat"})
_FIX_TYPES = frozenset({"fix", "perf"})
_LEVELS = ("patch", "minor", "major")


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed Conventional Commit message."""

    type: str
    scope: str | None
    subject: str
    breaking: bool
    breaking_notes: tuple[str, ...] = ()

    @property
    def header(self) -> str:
        scope = f"({self.scope})" if self.scope else ""
        bang = "!" if self.breaking else ""
        return f"{self.type}{scope}{bang}: {self.subject}"


def parse_commit(message: str) -> ConventionalCommit | None:
    """Parse ``message``; return ``None`` if it is not a Conventional Commit."""
    lines = message.strip().splitlines()
    if not lines:
        return None
    match = _HEADER_RE.match(lines[0])
    if match is None:
        return None
    notes = _breaking_notes(lines[1:])
    scope = match.group("scope")
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope is not None else None,
        subject=match.group("subject"),
        breaking=bool(match.group("bang")) or bool(notes),
        breaking_notes=notes,
    )


def _breaking_notes(lines: list[str]) -> tuple[str, ...]:
    """Collect ``BREAKING CHANGE`` footer values, including continuation lines."""
    notes: list[list[str]] = []
    collecting = False
    for line in lines:
        stripped = line.strip()
        footer = _BREAKING_FOOTER_RE.match(stripped)
        if footer is not None:
            notes.append([footer.group("text").strip()])
            collecting = True
        elif collecting and stripped and not _FOOTER_TOKEN_RE.match(stripped):
            notes[-1].append(stripped)
        else:
            collecting = False
    joined = (" ".join(part for part in parts if part) for parts in notes)
    return tuple(note for note in joined if note)


def bump_level(messages: Iterable[str], *, pre_1_0: bool = False) -> str | None:
    """Return ``"major"``, ``"minor"``, ``"patch"`` or ``None`` for ``messages``."""
    level = -1
    for message in messages:
        commit = parse_commit(message)
        if commit is None:
            continue
        if commit.breaking:
            level = max(level, 1 if pre_1_0 else 2)
        elif commit.type in _FEATURE_TYPES:
            level = max(level, 0 if pre_1_0 else 1)
        elif commit.type in _FIX_TYPES:
            level = max(level, 0)
    return _LEVELS[level] if level >= 0 else None


def next_version(base: str, messages: Iterable[str]) -> str:
    """Compute the next ``MAJOR.MINOR.PATCH`` version after ``base``.

    ``base`` may carry a leading ``v``; the result never does.  Raises
    :class:`ValueError` if ``base`` is not a plain semantic version.
    """
    match = _SEMVER_RE.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(match.group(name)) for name in ("major", "minor", "patch"))
    level = bump_level(messages, pre_1_0=major == 0)
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    if level == "patch":
        return f"{major}.{minor}.{patch + 1}"
    return f"{major}.{minor}.{patch}"


def render_release_notes(
    version: str, messages: Iterable[str], *, date: str | None = None
) -> str:
    """Render grouped Markdown release notes for ``version``.

    A breaking commit is listed under "Breaking Changes" (with its footer
    notes, or its subject when it only uses ``!``) and also under the
    section of its type.  Non-conventional messages are listed under "Other
    Changes" by their first line.
    """
    sections: dict[str, list[tuple[str, str]]] = {
        "Breaking Changes": [],
        "Features": [],
        "Bug Fixes": [],
        "Other Changes": [],
    }
    for message in messages:
        commit = parse_commit(message)
        if commit is None:
            first_line = message.strip().splitlines()[0] if message.strip() else ""
            if first_line:
                sections["Other Changes"].append(("", first_line.strip()))
            continue
        scope = commit.scope or ""
        if commit.breaking:
            for note in commit.breaking_notes or (commit.subject,):
                sections["Breaking Changes"].append((scope, note))
        if commit.type in _FEATURE_TYPES:
            sections["Features"].append((scope, commit.subject))
        elif commit.type in _FIX_TYPES:
            sections["Bug Fixes"].append((scope, commit.subject))
        else:
            sections["Other Changes"].append(("", commit.header))

    heading = f"## {version}" + (f" - {date}" if date else "")
    out = [heading, ""]
    if not any(sections.values()):
        out += ["No notable changes.", ""]
    for title, entries in sections.items():
        if not entries:
            continue
        out += [f"### {title}", ""]
        for scope, text in sorted(entries):
            out.append(f"- **{scope}:** {text}" if scope else f"- {text}")
        out.append("")
    return "\n".join(out)
