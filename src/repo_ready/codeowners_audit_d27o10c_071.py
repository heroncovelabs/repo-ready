"""GitHub CODEOWNERS parser, path matcher and unowned-file coverage auditor.

:func:`parse_codeowners` turns CODEOWNERS text into ordered :class:`Rule`
objects (comments and blank lines are skipped).  :func:`match_pattern` applies
gitignore-style matching: a pattern without a ``/`` (other than a trailing one)
matches at any depth, otherwise it is anchored at the repository root; a
trailing ``/`` matches directories only, and a directory pattern also owns
everything beneath it.  ``*`` and ``?`` never cross ``/``; ``**/`` and a
trailing ``/**`` span any number of directories.

:func:`audit_codeowners` resolves owners for a list of repository files using
GitHub's *last match wins* rule and reports:

* ``unowned``: files with no winning rule, or whose winning rule has no owners;
* ``dead_rules``: rules that match at least one file but never win for any;
* ``invalid_owners``: owner handles that are neither ``@user``, ``@org/team``
  nor an email address (such rules are ignored for resolution, as on GitHub);
* ``owner_counts``: deterministic per-owner file counts;
* ``coverage_percent``: owned files as a percentage of all files, rounded to
  two decimals (``100.0`` when there are no files).

Only the Python standard library is used; results are deterministic.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

__all__ = [
    "Rule",
    "parse_codeowners",
    "match_pattern",
    "is_valid_owner",
    "audit_codeowners",
]

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")
_MAX_USERNAME_LENGTH = 39


@dataclass(frozen=True)
class Rule:
    """One ``pattern owner...`` line; ``line`` is its 1-based line number."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        return tuple(o for o in self.owners if not is_valid_owner(o))

    @property
    def is_valid(self) -> bool:
        """A rule is usable for resolution when every owner handle is valid."""
        return not self.invalid_owners


def is_valid_owner(token: str) -> bool:
    """Return ``True`` for ``@user``, ``@org/team`` or an email address."""
    if not isinstance(token, str):
        return False
    if _USER_RE.match(token):
        return len(token) - 1 <= _MAX_USERNAME_LENGTH
    if _TEAM_RE.match(token):
        return token.index("/") - 1 <= _MAX_USERNAME_LENGTH
    return bool(_EMAIL_RE.match(token))


def parse_codeowners(content: str) -> tuple[Rule, ...]:
    """Parse CODEOWNERS text into rules in file order.

    Blank lines and lines whose first token starts with ``#`` are skipped; a
    token starting with ``#`` ends an entry's tokens (trailing comment).  A
    leading ``\\#`` escapes a pattern that starts with ``#``.  A pattern with no
    owners is kept (it makes matching paths unowned).

    Raises ``TypeError`` when ``content`` is not a string.
    """
    if not isinstance(content, str):
        raise TypeError("CODEOWNERS content must be a string")
    rules = []
    for number, raw in enumerate(content.splitlines(), start=1):
        tokens = raw.split()
        if not tokens or tokens[0].startswith("#"):
            continue
        pattern, *rest = tokens
        owners = []
        for token in rest:
            if token.startswith("#"):
                break
            owners.append(token)
        rules.append(Rule(number, pattern, tuple(owners)))
    return tuple(rules)


def _normalise_path(path: str) -> str:
    if not isinstance(path, str):
        raise TypeError("repository paths must be strings")
    cleaned = path.replace("\\", "/").lstrip("/")
    if cleaned.startswith("./"):
        cleaned = cleaned[2:]
    if not cleaned or cleaned.endswith("/"):
        raise ValueError(f"invalid repository path: {path!r}")
    return cleaned


def match_pattern(pattern: str, path: str) -> bool:
    """Return ``True`` when CODEOWNERS ``pattern`` matches repository ``path``.

    ``path`` is repository-relative (a leading ``/`` is ignored).  Raises
    ``ValueError`` for an empty pattern or an empty / directory-style path.
    """
    if not isinstance(pattern, str) or not pattern.strip():
        raise ValueError("pattern must be a non-empty string")
    path = _normalise_path(path)

    body = pattern
    if body.startswith("\\#"):
        body = body[1:]
    dir_only = body.endswith("/")
    body = body.strip("/") if dir_only else body.lstrip("/")
    if not body:
        return False
    anchored = pattern.startswith("/") or "/" in body
    regex = _compile(body, anchored)

    parts = path.split("/")
    candidates = ["/".join(parts[:end]) for end in range(1, len(parts))]
    if not dir_only:
        # ``docs/*`` and ``*`` only match direct children, not deeper files
        # through their directory component.
        if body == "*" or body.endswith("/*"):
            candidates = []
        candidates.append(path)
    return any(regex.fullmatch(candidate) for candidate in candidates)


def _compile(body: str, anchored: bool) -> re.Pattern[str]:
    out = [] if anchored else ["(?:.*/)?"]
    i = 0
    while i < len(body):
        if body.startswith("**/", i) and (i == 0 or body[i - 1] == "/"):
            out.append("(?:.*/)?")
            i += 3
        elif body.startswith("**", i) and i + 2 == len(body) and body[i - 1 : i] == "/":
            out.append(".*")
            i += 2
        elif body[i] == "*":
            out.append("[^/]*")
            i += 1
        elif body[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(body[i]))
            i += 1
    return re.compile("".join(out))


def _winner(rules: Sequence[Rule], path: str) -> Rule | None:
    for rule in reversed(rules):
        if rule.is_valid and match_pattern(rule.pattern, path):
            return rule
    return None


def audit_codeowners(content: str, files: Iterable[str]) -> dict:
    """Audit CODEOWNERS ``content`` against repository ``files``.

    Duplicate file entries are counted once.  Returns a dict with keys:

    * ``files_total``: number of distinct files audited.
    * ``owners``: ``{owner: file_count}`` sorted by owner, counting each file
      toward every owner of its winning rule.
    * ``owner_counts``: the same counts as a list of ``{"owner", "files"}``
      dicts sorted by owner (ties impossible since owners are unique).
    * ``owned``, ``unowned``: sorted lists of distinct paths.
    * ``unowned_paths``: alias of ``unowned``.
    * ``dead_rules``: ``{"line", "pattern"}`` dicts for valid rules that match
      at least one file but never win; sorted by line.
    * ``invalid_owners``: ``{"line", "pattern", "owner"}`` dicts for each
      malformed owner token, sorted by line then position.
    * ``coverage_percent``: ``round(100 * owned / total, 2)``; ``100.0`` when
      there are no files.
    * ``ok``: true when there are no unowned files, dead rules or invalid owners.

    Raises ``TypeError`` for non-string content or file entries and
    ``ValueError`` for empty or directory-style file paths.
    """
    rules = parse_codeowners(content)
    paths = sorted({_normalise_path(f) for f in files})

    invalid = [
        {"line": rule.line, "pattern": rule.pattern, "owner": owner}
        for rule in rules
        for owner in rule.invalid_owners
    ]

    owned: list[str] = []
    unowned: list[str] = []
    owner_files: dict[str, int] = {}
    winners: set[int] = set()
    for path in paths:
        rule = _winner(rules, path)
        if rule is None or not rule.owners:
            unowned.append(path)
            if rule is not None:
                winners.add(rule.line)
            continue
        winners.add(rule.line)
        owned.append(path)
        for owner in rule.owners:
            owner_files[owner] = owner_files.get(owner, 0) + 1

    dead = []
    for rule in rules:
        if not rule.is_valid or rule.line in winners:
            continue
        if any(match_pattern(rule.pattern, p) for p in paths):
            dead.append({"line": rule.line, "pattern": rule.pattern})

    total = len(paths)
    coverage = round(100.0 * len(owned) / total, 2) if total else 100.0
    owner_counts = [{"owner": o, "files": owner_files[o]} for o in sorted(owner_files)]
    return {
        "files_total": total,
        "owners": {o: owner_files[o] for o in sorted(owner_files)},
        "owner_counts": owner_counts,
        "owned": owned,
        "unowned": unowned,
        "unowned_paths": list(unowned),
        "dead_rules": dead,
        "invalid_owners": invalid,
        "coverage_percent": coverage,
        "ok": not (unowned or dead or invalid),
    }
