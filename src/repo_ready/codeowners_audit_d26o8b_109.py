"""CODEOWNERS parser, path matcher and unowned-file coverage auditor.

Last matching rule wins. A pattern without a slash (other than a trailing
one) matches at any depth; otherwise it is anchored at the repository root.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


def is_valid_owner(owner: str) -> bool:
    """Return True for an @user (<=39 chars), @org/team or email handle."""
    if owner.startswith("@") and "/" not in owner:
        return len(owner) - 1 <= 39 and bool(_USER_RE.match(owner))
    return bool(_TEAM_RE.match(owner) or _EMAIL_RE.match(owner))


def _compile(pattern: str) -> re.Pattern[str]:
    dir_only = pattern.endswith("/")
    body = pattern.rstrip("/") if dir_only else pattern
    anchored = "/" in body
    body = body.lstrip("/")
    segments = body.split("/")
    out: list[str] = []
    last = len(segments) - 1
    for i, seg in enumerate(segments):
        if seg == "**":
            if i == last:
                out.append(".*")  # trailing /** : everything beneath
            else:
                out.append("(?:[^/]+/)*")
            continue
        piece = ""
        for ch in seg:
            if ch == "*":
                piece += "[^/]*"
            elif ch == "?":
                piece += "[^/]"
            else:
                piece += re.escape(ch)
        out.append(piece + ("" if i == last else "/"))
    rx = "".join(out)
    if rx.endswith("/"):
        rx = rx[:-1]
    if segments[-1] == "**":
        suffix = ""
        if len(segments) > 1:
            rx = rx  # "dir/" + ".*"
    elif dir_only:
        suffix = "/.*"
    elif segments[-1] == "*":
        suffix = ""
    else:
        suffix = "(?:/.*)?"
    prefix = "" if anchored else "(?:.*/)?"
    return re.compile("^" + prefix + rx + suffix + "$", re.DOTALL)


@dataclass(frozen=True)
class Rule:
    line: int
    pattern: str
    owners: tuple[str, ...]
    _rx: re.Pattern[str] = field(repr=False, compare=False, default=None)  # type: ignore[assignment]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        return tuple(o for o in self.owners if not is_valid_owner(o))

    def matches(self, path: str) -> bool:
        return bool(self._rx.match(path.lstrip("/")))


def parse_codeowners(text: str) -> list[Rule]:
    """Parse CODEOWNERS text into ordered rules (comments/blank lines skipped)."""
    rules: list[Rule] = []
    for no, raw in enumerate(text.splitlines(), 1):
        tokens: list[str] = []
        for tok in raw.split():
            if tok.startswith("#"):
                break
            tokens.append(tok)
        if not tokens:
            continue
        pattern = tokens[0]
        if pattern.startswith("\\#"):
            pattern = pattern[1:]
        rules.append(Rule(no, pattern, tuple(tokens[1:]), _compile(pattern)))
    return rules


def _effective_rule(rules: list[Rule], path: str) -> Rule | None:
    for rule in reversed(rules):
        if rule.invalid_owners:
            continue  # GitHub skips lines with invalid owners
        if rule.matches(path):
            return rule
    return None


def resolve_owners(rules: list[Rule], path: str) -> tuple[str, ...]:
    """Owners of ``path`` by last-match-wins; empty tuple if unowned."""
    rule = _effective_rule(rules, path)
    return rule.owners if rule else ()


@dataclass(frozen=True)
class AuditReport:
    owners_by_file: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[Rule, ...]
    invalid_owners: tuple[tuple[int, str], ...]
    owner_counts: dict[str, int]
    total_files: int
    coverage_percent: float


def audit_codeowners(text: str, files: Iterable[str]) -> AuditReport:
    """Audit CODEOWNERS ``text`` against a repository file list."""
    rules = parse_codeowners(text)
    paths = sorted({f.lstrip("/") for f in files if f.strip("/")})
    owners_by_file: dict[str, tuple[str, ...]] = {}
    used: set[int] = set()
    counts: dict[str, int] = {}
    for p in paths:
        rule = _effective_rule(rules, p)
        if rule is not None:
            used.add(rule.line)
        owners = rule.owners if rule else ()
        owners_by_file[p] = owners
        for o in set(owners):
            counts[o] = counts.get(o, 0) + 1
    unowned = tuple(p for p in paths if not owners_by_file[p])
    dead = tuple(r for r in rules if not r.invalid_owners and r.line not in used)
    invalid = tuple((r.line, o) for r in rules for o in r.invalid_owners)
    total = len(paths)
    pct = round(100.0 * (total - len(unowned)) / total, 2) if total else 0.0
    return AuditReport(
        owners_by_file=owners_by_file,
        unowned=unowned,
        dead_rules=dead,
        invalid_owners=invalid,
        owner_counts=dict(sorted(counts.items())),
        total_files=total,
        coverage_percent=pct,
    )
