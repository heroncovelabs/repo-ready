"""Scan text lines for prefix/entropy token patterns (variant d28d-058).

Stdlib only.  Findings carry redacted lines, never the secret itself.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

__all__ = ["TokenRule", "LineFinding", "shannon_entropy", "redact", "scan_lines"]

_MASK = "********"
_SEPARATORS = " \t\"'=:,;()[]{}<>"


@dataclass(frozen=True)
class TokenRule:
    name: str
    prefix: str
    min_length: int = 20
    min_entropy: float = 3.0


@dataclass(frozen=True)
class LineFinding:
    line: int
    rule: str
    redacted_line: str


def shannon_entropy(text: str) -> float:
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if not text:
        return 0.0
    n = len(text)
    return -sum(c / n * math.log2(c / n) for c in Counter(text).values())


def redact(token: str) -> str:
    if not isinstance(token, str):
        raise TypeError("token must be a string")
    return token[: len(token) // 4] + _MASK


def _tokens(line: str) -> list[str]:
    out, cur = [], []
    for ch in line:
        if ch in _SEPARATORS:
            if cur:
                out.append("".join(cur))
                cur = []
        else:
            cur.append(ch)
    if cur:
        out.append("".join(cur))
    return out


def _validate_rule(rule: object) -> None:
    if not isinstance(rule, TokenRule):
        raise TypeError("rules must be TokenRule instances")
    if not isinstance(rule.name, str) or not rule.name.strip():
        raise ValueError("rule name must be non-blank")
    if not isinstance(rule.prefix, str) or not rule.prefix:
        raise ValueError("rule prefix must be non-empty")
    if isinstance(rule.min_length, bool) or not isinstance(rule.min_length, int):
        raise TypeError("min_length must be int")
    if rule.min_length < 1:
        raise ValueError("min_length must be >= 1")
    if isinstance(rule.min_entropy, bool) or not isinstance(rule.min_entropy, (int, float)):
        raise TypeError("min_entropy must be a number")
    if rule.min_entropy < 0:
        raise ValueError("min_entropy must be >= 0")


def scan_lines(lines, rules, allowlist=()) -> list[LineFinding]:
    """Return findings sorted by (line, rule).

    Tokens in ``allowlist`` (exact match) or lines containing an allowlisted
    token are ignored.  Line numbers are 1-based.
    """
    if isinstance(lines, (str, bytes)) or not hasattr(lines, "__iter__"):
        raise TypeError("lines must be an iterable of strings")
    if isinstance(rules, (str, bytes)) or not hasattr(rules, "__iter__"):
        raise TypeError("rules must be an iterable of TokenRule")
    if isinstance(allowlist, (str, bytes)) or not hasattr(allowlist, "__iter__"):
        raise TypeError("allowlist must be an iterable of strings")
    rules = list(rules)
    for r in rules:
        _validate_rule(r)
    allow = list(allowlist)
    for a in allow:
        if not isinstance(a, str):
            raise TypeError("allowlist entries must be strings")
    allowed = set(allow)
    findings: set[tuple[int, str, str]] = set()
    for i, line in enumerate(lines, start=1):
        if not isinstance(line, str):
            raise TypeError("each line must be a string")
        for tok in _tokens(line):
            if tok in allowed:
                continue
            for r in rules:
                if (
                    tok.startswith(r.prefix)
                    and len(tok) >= r.min_length
                    and shannon_entropy(tok) >= r.min_entropy
                ):
                    findings.add((i, r.name, line.replace(tok, redact(tok))))
    return [LineFinding(a, b, c) for a, b, c in sorted(findings)]
