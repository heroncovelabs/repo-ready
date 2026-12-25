"""Conventional Commits parser and deterministic SemVer release-notes builder.

``parse_commit`` turns a commit message into a :class:`Commit`, following the
`Conventional Commits 1.0.0 <https://www.conventionalcommits.org/>`_ header
grammar ``type(scope)!: subject`` plus ``BREAKING CHANGE:`` /
``BREAKING-CHANGE:`` footers.  Messages that do not match the grammar are
still returned, flagged as non-conventional, so no commit is silently dropped.

``next_version`` computes the next ``MAJOR.MINOR.PATCH`` version:

- ``>= 1.0.0``: breaking change -> major, ``feat`` -> minor, ``fix``/``perf``
  -> patch;
- ``0.x`` (pre-1.0, where the public API is not yet stable): breaking change
  -> minor, ``feat`` -> minor, ``fix``/``perf`` -> patch.  A pre-1.0 project
  never jumps to ``1.0.0`` implicitly;
- no releasable commit: the base version is returned unchanged.

``render_release_notes`` produces Markdown grouped as Breaking Changes,
Features, Bug Fixes and Other Changes (empty groups omitted).  Each commit
appears in exactly one group and entries are sorted by scope then text, so the
output does not depend on the order of the input commits.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Optional

__all__ = ["Commit", "parse_commit", "next_version", "render_release_notes"]

_HEADER_RE = re.compile(
    r"^(?P<type>[A-Za-z][A-Za-z0-9-]*)"
    r"(?:\((?P<scope>[^()\r\n]+)\))?"
    r"(?P<bang>!)?"
    r": (?P<subject>\S.*)$"
)
_FOOTER_RE = re.compile(r"^(?P<token>BREAKING[ -]CHANGE|[A-Za-z0-9-]+)(?:: | #)(?P<value>.*)$")
_BREAKING_TOKENS = frozenset({"BREAKING CHANGE", "BREAKING-CHANGE"})
_VERSION_RE = re.compile(r"^v?(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")
_PATCH_TYPES = frozenset({"fix", "perf"})

_GROUPS = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Bug Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class Commit:
    """A parsed commit message.

    ``type`` is lower-cased and ``None`` for non-conventional messages, whose
    ``subject`` is their first non-empty line.  ``breaking_description`` holds
    the ``BREAKING CHANGE`` footer text, if any.
    """

    type: Optional[str]
    scope: Optional[str]
    subject: str
    breaking: bool = False
    breaking_description: Optional[str] = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


def parse_commit(message: str) -> Commit:
    """Parse a single commit message into a :class:`Commit`."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    if match is None:
        return Commit(type=None, scope=None, subject=header)

    scope = match.group("scope")
    breaking_description = _breaking_footer(lines[1:])
    return Commit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope else None,
        subject=match.group("subject").strip(),
        breaking=bool(match.group("bang")) or breaking_description is not None,
        breaking_description=breaking_description,
    )


def _breaking_footer(body_lines: list[str]) -> Optional[str]:
    """Return the text of the first BREAKING CHANGE footer, joining its
    continuation lines up to the next footer token or blank line."""
    collected: Optional[list[str]] = None
    for line in body_lines:
        stripped = line.strip()
        footer = _FOOTER_RE.match(stripped)
        if collected is not None:
            if not stripped or footer is not None:
                break
            collected.append(stripped)
        elif footer is not None and footer.group("token") in _BREAKING_TOKENS:
            collected = [footer.group("value").strip()]
    if collected is None:
        return None
    return " ".join(part for part in collected if part)


def _bump(commits: Iterable[Commit]) -> Optional[str]:
    level = None
    for commit in commits:
        if commit.breaking:
            return "major"
        if commit.type == "feat":
            level = "minor"
        elif commit.type in _PATCH_TYPES and level is None:
            level = "patch"
    return level


def next_version(base: str, commits: Iterable[Commit]) -> str:
    """Return the next SemVer version after ``base`` for ``commits``.

    ``base`` must be ``MAJOR.MINOR.PATCH`` with an optional leading ``v``,
    which is not carried over to the result.
    """
    match = _VERSION_RE.match(base.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base!r}")
    major, minor, patch = (int(part) for part in match.groups())

    level = _bump(commits)
    if level is None:
        return f"{major}.{minor}.{patch}"
    if major == 0 and level == "major":
        level = "minor"
    if level == "major":
        return f"{major + 1}.0.0"
    if level == "minor":
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def _group_of(commit: Commit) -> str:
    if commit.breaking:
        return "breaking"
    if commit.type in ("feat", "fix"):
        return commit.type
    return "other"


def _entry(commit: Commit, group: str) -> str:
    text = commit.subject
    if group == "breaking" and commit.breaking_description:
        text = commit.breaking_description
    elif group == "other" and commit.type is not None:
        text = f"{commit.type}: {text}"
    if commit.scope:
        return f"- **{commit.scope}:** {text}"
    return f"- {text}"


def render_release_notes(version: str, commits: Iterable[Commit]) -> str:
    """Render grouped Markdown release notes for ``version``."""
    grouped: dict[str, list[tuple[str, str]]] = {key: [] for key, _ in _GROUPS}
    for commit in commits:
        group = _group_of(commit)
        grouped[group].append((commit.scope or "", _entry(commit, group)))

    out = [f"## {version}", ""]
    for key, title in _GROUPS:
        if not grouped[key]:
            continue
        out.extend([f"### {title}", ""])
        out.extend(entry for _, entry in sorted(grouped[key]))
        out.append("")
    if len(out) == 2:
        out.extend(["_No changes._", ""])
    return "\n".join(out)
