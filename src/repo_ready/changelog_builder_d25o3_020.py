"""Conventional Commits parsing and deterministic SemVer release notes.

``parse_commit`` splits a commit message following the `Conventional
Commits <https://www.conventionalcommits.org/>`_ specification into its
type, optional scope, subject and breaking-change information (either the
``!`` marker before the colon or a ``BREAKING CHANGE:`` /
``BREAKING-CHANGE:`` footer).  Messages that do not follow the convention
are still returned, flagged with ``conventional=False``.

``next_version`` computes the next ``MAJOR.MINOR.PATCH`` version from a base
version and a list of commits:

- a breaking change bumps MAJOR, a ``feat`` bumps MINOR and a ``fix`` bumps
  PATCH; the largest bump wins;
- before 1.0.0 (``0.y.z``) the public API is not yet stable, so a breaking
  change bumps MINOR instead of MAJOR (features still bump MINOR and fixes
  PATCH);
- commits that are neither breaking, ``feat`` nor ``fix`` (including
  non-conventional ones) do not trigger a release, so the base version is
  returned unchanged.

``render_release_notes`` renders grouped Markdown with sections in a fixed
order (breaking changes, features, fixes, other changes).  Entries inside a
section are sorted, so the output does not depend on commit order.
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
_FOOTER_RE = re.compile(
    r"^(?P<token>BREAKING CHANGE|[A-Za-z0-9-]+)(?:: | #)(?P<value>.*)$"
)
_BREAKING_TOKENS = frozenset({"BREAKING CHANGE", "BREAKING-CHANGE"})
_BASE_VERSION_RE = re.compile(
    r"^v?(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$"
)

_SECTIONS = (
    ("breaking", "Breaking Changes"),
    ("feat", "Features"),
    ("fix", "Fixes"),
    ("other", "Other Changes"),
)


@dataclass(frozen=True)
class ConventionalCommit:
    """A parsed commit message.

    ``type`` is lower-cased and ``None`` for non-conventional messages, whose
    ``subject`` is simply the first non-blank line.  ``breaking_note`` holds
    the ``BREAKING CHANGE`` footer text, or the subject when the commit is
    marked breaking only with ``!``.
    """

    type: str | None
    scope: str | None
    subject: str
    breaking: bool = False
    breaking_note: str | None = None

    @property
    def conventional(self) -> bool:
        return self.type is not None


CommitLike = str | ConventionalCommit


def parse_commit(message: str) -> ConventionalCommit:
    """Parse ``message`` as a Conventional Commit."""
    lines = message.strip().splitlines()
    header = lines[0].strip() if lines else ""
    match = _HEADER_RE.match(header)
    scope = match.group("scope") if match else None
    if match is None or (scope is not None and not scope.strip()):
        return ConventionalCommit(type=None, scope=None, subject=header)

    subject = match.group("subject").strip()
    footer_note = _breaking_footer(lines[1:])
    breaking = bool(match.group("bang")) or footer_note is not None
    return ConventionalCommit(
        type=match.group("type").lower(),
        scope=scope.strip() if scope is not None else None,
        subject=subject,
        breaking=breaking,
        breaking_note=(footer_note or subject) if breaking else None,
    )


def _breaking_footer(body_lines: list[str]) -> str | None:
    """Return the first ``BREAKING CHANGE`` footer value, if any.

    A footer value continues over following lines until the next footer
    token, as allowed by the specification.
    """
    note: list[str] | None = None
    for line in body_lines:
        footer = _FOOTER_RE.match(line)
        if note is not None:
            if footer:
                break
            note.append(line.strip())
        elif footer and footer.group("token") in _BREAKING_TOKENS:
            note = [footer.group("value").strip()]
    if note is None:
        return None
    return " ".join(part for part in note if part) or None


def _as_commit(commit: CommitLike) -> ConventionalCommit:
    return commit if isinstance(commit, ConventionalCommit) else parse_commit(commit)


def next_version(base_version: str, commits: Iterable[CommitLike]) -> str:
    """Return the version following ``base_version`` for ``commits``.

    ``base_version`` must be ``MAJOR.MINOR.PATCH`` with an optional leading
    ``v``; the result never carries the prefix.
    """
    match = _BASE_VERSION_RE.match(base_version.strip())
    if match is None:
        raise ValueError(f"invalid base version: {base_version!r}")
    major, minor, patch = (int(part) for part in match.group("major", "minor", "patch"))

    parsed = [_as_commit(commit) for commit in commits]
    if any(commit.breaking for commit in parsed):
        bump = "major" if major > 0 else "minor"
    elif any(commit.type == "feat" for commit in parsed):
        bump = "minor"
    elif any(commit.type == "fix" for commit in parsed):
        bump = "patch"
    else:
        return f"{major}.{minor}.{patch}"

    if bump == "major":
        return f"{major + 1}.0.0"
    if bump == "minor":
        return f"{major}.{minor + 1}.0"
    return f"{major}.{minor}.{patch + 1}"


def _entry(label: str | None, text: str) -> str:
    return f"- **{label}:** {text}" if label else f"- {text}"


def render_release_notes(version: str, commits: Iterable[CommitLike]) -> str:
    """Render Markdown release notes for ``version``.

    Breaking commits appear under "Breaking Changes" (with their breaking
    note) as well as under their type's section.  Empty sections are
    omitted.
    """
    groups: dict[str, list[str]] = {key: [] for key, _ in _SECTIONS}
    for commit in map(_as_commit, commits):
        if commit.breaking:
            groups["breaking"].append(_entry(commit.scope, commit.breaking_note or ""))
        if commit.type in ("feat", "fix"):
            groups[commit.type].append(_entry(commit.scope, commit.subject))
        elif commit.conventional:
            label = f"{commit.type}({commit.scope})" if commit.scope else commit.type
            groups["other"].append(_entry(label, commit.subject))
        else:
            groups["other"].append(_entry(None, commit.subject))

    lines = [f"## {version}"]
    for key, title in _SECTIONS:
        if groups[key]:
            lines += ["", f"### {title}", "", *sorted(groups[key])]
    if len(lines) == 1:
        lines += ["", "No changes."]
    return "\n".join(lines) + "\n"
