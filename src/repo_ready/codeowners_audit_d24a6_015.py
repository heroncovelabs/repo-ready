"""CODEOWNERS parser, path matcher and unowned-file coverage auditor.

Last matching rule wins. A rule containing an invalid owner handle is reported
and ignored when resolving. A rule with no owners makes matching paths unowned.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9]){0,38}$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9](?:-?[A-Za-z0-9])*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+$")


def is_valid_owner(owner: str) -> bool:
    """Return True for @user, @org/team or email owner handles."""
    return bool(_USER_RE.match(owner) or _TEAM_RE.match(owner) or _EMAIL_RE.match(owner))


@dataclass(frozen=True)
class Rule:
    line: int
    pattern: str
    owners: tuple[str, ...]
    regex: re.Pattern[str]

    @property
    def invalid_owners(self) -> tuple[str, ...]:
        return tuple(o for o in self.owners if not is_valid_owner(o))

    def matches(self, path: str) -> bool:
        return self.regex.match(path) is not None


def _compile(pattern: str) -> re.Pattern[str]:
    dir_only = pattern.endswith("/")
    body = pattern.rstrip("/")
    anchored = body.startswith("/") or "/" in body
    body = body.lstrip("/")
    out: list[str] = []
    i = 0
    n = len(body)
    while i < n:
        if body.startswith("**/", i) and (i == 0 or body[i - 1] == "/"):
            out.append("(?:.*/)?")
            i += 3
        elif body.startswith("/**", i) and i + 3 == n:
            out.append("/.*")
            i += 3
        elif body[i] == "*":
            j = i
            while j < n and body[j] == "*":
                j += 1
            out.append("[^/]*")
            i = j
        elif body[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(body[i]))
            i += 1
    core = "".join(out)
    prefix = "" if anchored else "(?:.*/)?"
    if body.endswith("/**"):
        tail = ""
    elif dir_only:
        tail = "/.+"
    elif body.endswith("/*"):
        tail = ""
    else:
        tail = "(?:/.*)?"
    return re.compile("^" + prefix + core + tail + "$")


def parse_codeowners(text: str) -> list[Rule]:
    """Parse CODEOWNERS text into ordered rules (comments/blank lines skipped)."""
    rules: list[Rule] = []
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        tokens: list[str] = []
        for tok in line.split():
            if tok.startswith("#"):
                break
            tokens.append(tok)
        if not tokens:
            continue
        pattern = tokens[0]
        rules.append(Rule(number, pattern, tuple(tokens[1:]), _compile(pattern)))
    return rules


def _winner(rules: list[Rule], path: str) -> Rule | None:
    for rule in reversed(rules):
        if rule.invalid_owners:
            continue
        if rule.matches(path):
            return rule
    return None


def resolve_owners(rules: list[Rule], path: str) -> tuple[str, ...]:
    """Return effective owners of ``path`` (last match wins); empty if unowned."""
    path = path.lstrip("/")
    rule = _winner(rules, path)
    return rule.owners if rule else ()


def audit_codeowners(text: str, files: list[str]) -> dict:
    """Audit CODEOWNERS ``text`` against repository ``files``.

    Returns unowned paths, dead (fully shadowed) rule lines, invalid owners,
    per-owner file counts and coverage percentage.
    """
    rules = parse_codeowners(text)
    paths = sorted({f.lstrip("/") for f in files})
    wins: dict[int, int] = {}
    counts: dict[str, int] = {}
    unowned: list[str] = []
    for path in paths:
        rule = _winner(rules, path)
        if rule is not None:
            wins[rule.line] = wins.get(rule.line, 0) + 1
        if rule is None or not rule.owners:
            unowned.append(path)
            continue
        for owner in set(rule.owners):
            counts[owner] = counts.get(owner, 0) + 1
    dead = [
        r.line
        for r in rules
        if not r.invalid_owners
        and r.line not in wins
        and any(r.matches(p) for p in paths)
    ]
    invalid = [
        {"line": r.line, "owner": o} for r in rules for o in r.invalid_owners
    ]
    total = len(paths)
    covered = total - len(unowned)
    coverage = round(100.0 * covered / total, 2) if total else 100.0
    return {
        "total_files": total,
        "owned_files": covered,
        "unowned": unowned,
        "dead_rules": dead,
        "invalid_owners": invalid,
        "owner_counts": dict(sorted(counts.items())),
        "coverage_percent": coverage,
    }
