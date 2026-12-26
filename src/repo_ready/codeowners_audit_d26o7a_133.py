"""CODEOWNERS parser, path matcher and unowned-file coverage auditor."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Sequence, Union

_USER_RE = re.compile(r"^@[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})$")
_TEAM_RE = re.compile(r"^@[A-Za-z0-9][A-Za-z0-9-]{0,38}/[A-Za-z0-9_.-]+$")
_EMAIL_RE = re.compile(r"^[^@\s/]+@[^@\s/]+\.[^@\s/]+$")


def _norm(path: str) -> str:
    path = path.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path.lstrip("/")


@dataclass(frozen=True)
class Rule:
    pattern: str
    owners: tuple[str, ...]
    line: int
    regex: "re.Pattern[str] | None" = field(compare=False, repr=False, default=None)

    def matches(self, path: str) -> bool:
        regex = self.regex if self.regex is not None else compile_pattern(self.pattern)
        return regex.match(_norm(path)) is not None


@dataclass(frozen=True)
class AuditReport:
    owners_by_file: dict[str, tuple[str, ...]]
    unowned: tuple[str, ...]
    dead_rules: tuple[Rule, ...]
    invalid_owners: tuple[tuple[int, str], ...]
    owner_counts: dict[str, int]
    total_files: int
    owned_files: int
    coverage_percent: float


def is_valid_owner(owner: str) -> bool:
    return bool(_USER_RE.match(owner) or _TEAM_RE.match(owner) or _EMAIL_RE.match(owner))


def _strip_comment(line: str) -> str:
    out = []
    i = 0
    while i < len(line):
        ch = line[i]
        if ch == "\\" and i + 1 < len(line):
            out.append(line[i : i + 2])
            i += 2
            continue
        if ch == "#" and (i == 0 or line[i - 1].isspace()):
            break
        out.append(ch)
        i += 1
    return "".join(out)


def _split(line: str) -> list[str]:
    tokens: list[str] = []
    cur = ""
    i = 0
    while i < len(line):
        ch = line[i]
        if ch == "\\" and i + 1 < len(line):
            cur += line[i : i + 2]
            i += 2
            continue
        if ch.isspace():
            if cur:
                tokens.append(cur)
                cur = ""
        else:
            cur += ch
        i += 1
    if cur:
        tokens.append(cur)
    return tokens


def compile_pattern(pattern: str) -> "re.Pattern[str]":
    """Compile a CODEOWNERS (gitignore-style) pattern to an anchored regex."""
    pat = pattern
    dir_only = pat.endswith("/")
    if dir_only:
        pat = pat.rstrip("/")
    anchored = pat.startswith("/") or "/" in pat
    pat = pat.lstrip("/")
    out = []
    i = 0
    while i < len(pat):
        ch = pat[i]
        if ch == "\\" and i + 1 < len(pat):
            out.append(re.escape(pat[i + 1]))
            i += 2
        elif ch == "*":
            if pat.startswith("**", i):
                j = i + 2
                if pat.startswith("/", j) and (i == 0 or pat[i - 1] == "/"):
                    out.append("(?:.*/)?")
                    i = j + 1
                else:
                    out.append(".*")
                    i = j
            else:
                out.append("[^/]*")
                i += 1
        elif ch == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(ch))
            i += 1
    body = "".join(out)
    prefix = "" if anchored else "(?:.*/)?"
    # A match on a directory also covers everything below it.
    suffix = "/.*" if dir_only else "(?:/.*)?"
    return re.compile(prefix + body + suffix + r"\Z", re.DOTALL)


def parse_codeowners(text: str) -> list[Rule]:
    rules: list[Rule] = []
    for lineno, raw in enumerate(text.splitlines(), 1):
        tokens = _split(_strip_comment(raw))
        if not tokens:
            continue
        rules.append(Rule(tokens[0], tuple(tokens[1:]), lineno, compile_pattern(tokens[0])))
    return rules


def resolve_owners(rules: Sequence[Rule], path: str) -> tuple[str, ...]:
    """Last matching rule wins; returns () if unowned."""
    for rule in reversed(rules):
        if rule.matches(path):
            return rule.owners
    return ()


def audit(rules_or_text: Union[str, Sequence[Rule]], files: Iterable[str]) -> AuditReport:
    if isinstance(rules_or_text, str):
        rules = parse_codeowners(rules_or_text)
    else:
        rules = list(rules_or_text)
    paths = sorted({_norm(f) for f in files if _norm(f)})
    owners_by_file: dict[str, tuple[str, ...]] = {}
    winners: set[int] = set()
    for p in paths:
        owners_by_file[p] = ()
        for idx in range(len(rules) - 1, -1, -1):
            if rules[idx].matches(p):
                owners_by_file[p] = rules[idx].owners
                winners.add(idx)
                break
    # Dead (shadowed) rules never decide ownership for any listed file.
    dead = tuple(r for i, r in enumerate(rules) if i not in winners)
    invalid = tuple((r.line, o) for r in rules for o in r.owners if not is_valid_owner(o))
    unowned = tuple(p for p in paths if not owners_by_file[p])
    counts: dict[str, int] = {}
    for p in paths:
        for o in owners_by_file[p]:
            counts[o] = counts.get(o, 0) + 1
    counts = dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))
    total = len(paths)
    owned = total - len(unowned)
    pct = round(100.0 * owned / total, 2) if total else 100.0
    return AuditReport(owners_by_file, unowned, dead, invalid, counts, total, owned, pct)
