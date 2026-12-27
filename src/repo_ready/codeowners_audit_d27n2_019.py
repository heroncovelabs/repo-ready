"""CODEOWNERS parser, path matcher and coverage auditor.

Rules follow GitHub semantics: the last matching rule wins; a pattern without
a ``/`` (other than a trailing one) matches at any depth, otherwise it is
anchored at the repository root; a pattern naming a directory owns everything
beneath it (except a final ``*`` segment, which matches direct children only);
``*`` and ``?`` never cross ``/``; ``**`` spans directories. A rule with an
invalid owner is skipped when resolving, and a rule with no owners clears
ownership for matching paths.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


class CodeownersError(ValueError):
    """Raised for malformed input."""


def is_valid_owner(owner: str) -> bool:
    """Return True for a ``@user``, ``@org/team`` or email owner."""
    if _EMAIL_RE.match(owner):
        return True
    if _USER_RE.match(owner):
        return len(owner) - 1 <= 39
    return bool(_TEAM_RE.match(owner)) and len(owner.split("/")[0]) - 1 <= 39


def _compile(pattern: str) -> re.Pattern[str]:
    body = pattern
    dir_only = body.endswith("/")
    anchored = body.startswith("/") or "/" in body.rstrip("/")
    body = body.strip("/") if dir_only else body.lstrip("/")
    last = body.rsplit("/", 1)[-1]
    out: list[str] = []
    i = 0
    while i < len(body):
        ch = body[i]
        if body.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif body.startswith("/**", i) and i + 3 == len(body):
            out.append("/.+")
            i += 3
        elif body.startswith("**", i):
            out.append(".*")
            i += 2
        elif ch == "*":
            out.append("[^/]*")
            i += 1
        elif ch == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(ch))
            i += 1
    regex = "".join(out)
    prefix = "" if anchored else "(?:.*/)?"
    if dir_only:
        suffix = "/.+"
    elif last == "*" and "/" in body:
        suffix = ""
    elif regex.endswith("/.+"):
        suffix = ""
    else:
        suffix = "(?:/.*)?"
    return re.compile("^" + prefix + regex + suffix + "$")


def _norm_path(path: str) -> str:
    if not isinstance(path, str):
        raise CodeownersError("path must be a string")
    norm = path.replace("\\", "/").strip().lstrip("/")
    while norm.startswith("./"):
        norm = norm[2:]
    if not norm:
        raise CodeownersError("empty path")
    return norm


@dataclass(frozen=True)
class Rule:
    """One ``pattern owner...`` line; ``line`` is 1-based."""

    line: int
    pattern: str
    owners: tuple[str, ...]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        return tuple(o for o in self.owners if not is_valid_owner(o))

    def matches(self, path: str) -> bool:
        return _compile(self.pattern).match(_norm_path(path)) is not None


def parse_codeowners(text: str) -> list[Rule]:
    """Parse CODEOWNERS text, ignoring blank lines and ``#`` comments."""
    if not isinstance(text, str):
        raise CodeownersError("text must be a string")
    rules: list[Rule] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        tokens: list[str] = []
        for tok in raw.split():
            if tok.startswith("#"):
                break
            tokens.append(tok)
        if tokens:
            rules.append(Rule(number, tokens[0], tuple(tokens[1:])))
    return rules


def resolve_owner_rule(rules: list[Rule], path: str) -> Rule | None:
    """Return the winning rule for ``path`` (last valid match), or None."""
    for rule in reversed(rules):
        if not rule.invalid_owners and rule.matches(path):
            return rule
    return None


def resolve_owners(rules: list[Rule], path: str) -> tuple[str, ...]:
    """Return effective owners of ``path`` (empty when unowned)."""
    rule = resolve_owner_rule(rules, path)
    return rule.owners if rule else ()


@dataclass(frozen=True)
class DeadRule:
    line: int
    pattern: str
    reason: str  # "shadowed" or "no-match"


@dataclass(frozen=True)
class AuditReport:
    total_files: int
    owned_files: int
    unowned_files: tuple[str, ...]
    dead_rules: tuple[DeadRule, ...]
    invalid_owners: tuple[tuple[int, str], ...]
    owner_counts: tuple[tuple[str, int], ...]
    coverage_percent: float


def audit_codeowners(text: str | list[Rule], files: Iterable[str]) -> AuditReport:
    """Audit CODEOWNERS ``text`` (or parsed rules) against ``files``."""
    rules = parse_codeowners(text) if isinstance(text, str) else list(text)
    if isinstance(files, (str, bytes)):
        raise CodeownersError("files must be an iterable of paths")
    paths = sorted({_norm_path(f) for f in files})
    winners: dict[int, int] = {}
    matched: set[int] = set()
    counts: dict[str, int] = {}
    unowned: list[str] = []
    for path in paths:
        for idx, rule in enumerate(rules):
            if not rule.invalid_owners and rule.matches(path):
                matched.add(idx)
        win = resolve_owner_rule(rules, path)
        if win is None or not win.owners:
            unowned.append(path)
            if win is not None:
                winners[rules.index(win)] = winners.get(rules.index(win), 0) + 1
            continue
        winners[rules.index(win)] = winners.get(rules.index(win), 0) + 1
        for owner in dict.fromkeys(win.owners):
            counts[owner] = counts.get(owner, 0) + 1
    dead: list[DeadRule] = []
    invalid: list[tuple[int, str]] = []
    for idx, rule in enumerate(rules):
        invalid.extend((rule.line, o) for o in rule.invalid_owners)
        if rule.invalid_owners:
            continue
        if idx not in winners:
            dead.append(DeadRule(rule.line, rule.pattern, "shadowed" if idx in matched else "no-match"))
    total = len(paths)
    owned = total - len(unowned)
    pct = 100.0 if total == 0 else float(round(Fraction(owned * 100, total), 2))
    return AuditReport(
        total_files=total,
        owned_files=owned,
        unowned_files=tuple(unowned),
        dead_rules=tuple(dead),
        invalid_owners=tuple(invalid),
        owner_counts=tuple(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        coverage_percent=pct,
    )
