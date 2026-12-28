"""Scan text lines for credential-shaped tokens (variant d28d-128).

``scan_lines(lines)`` takes a sequence of text lines and reports every token
that matches a :class:`TokenRule`. A token is a maximal run of characters from
``[A-Za-z0-9_+/=.-]``. A rule matches when the token starts with the rule's
prefix, is at least ``min_length`` characters long and has a Shannon entropy
of at least ``min_entropy`` bits per character. Tokens whose exact value is in
the allowlist are skipped. Each token produces at most one finding, reported
by the first matching rule in the order the rules were given.

Reports never contain the raw token: :class:`SecretFinding` carries the
1-based line number, the 1-based start column, the rule name, the token length
and the line with the token replaced by :data:`REDACTED`.

Invalid arguments raise ``TypeError`` (wrong type) or ``ValueError`` (wrong
value). Every line and every rule is validated, even when it cannot change the
result. Output is sorted by ``(line_number, column, rule)``, so results are
deterministic. Only the Python standard library is used.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

__all__ = [
    "DEFAULT_RULES",
    "MAX_ENTROPY_BITS",
    "REDACTED",
    "SecretFinding",
    "TokenRule",
    "scan_lines",
    "scan_text",
    "shannon_entropy",
]

REDACTED = "[REDACTED]"
MAX_ENTROPY_BITS = 8.0

_TOKEN = re.compile(r"[A-Za-z0-9_+/=.\-]+")


@dataclass(frozen=True)
class TokenRule:
    """A named token shape: a prefix, a minimum length and a minimum entropy.

    ``prefix`` may be empty, which makes the rule match on length and entropy
    alone. ``min_entropy`` is in bits per character, from 0 to
    :data:`MAX_ENTROPY_BITS`.
    """

    name: str
    prefix: str = ""
    min_length: int = 1
    min_entropy: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise TypeError("rule name must be a str")
        if not self.name:
            raise ValueError("rule name must not be empty")
        if not isinstance(self.prefix, str):
            raise TypeError("rule prefix must be a str")
        if isinstance(self.min_length, bool) or not isinstance(self.min_length, int):
            raise TypeError("rule min_length must be an int")
        if self.min_length < 1:
            raise ValueError("rule min_length must be at least 1")
        if isinstance(self.min_entropy, bool) or not isinstance(self.min_entropy, (int, float)):
            raise TypeError("rule min_entropy must be a number")
        # Compare ints directly: float() on a huge int raises OverflowError.
        if isinstance(self.min_entropy, float) and not math.isfinite(self.min_entropy):
            raise ValueError("rule min_entropy must be finite")
        if not 0 <= self.min_entropy <= MAX_ENTROPY_BITS:
            raise ValueError(f"rule min_entropy must be between 0 and {MAX_ENTROPY_BITS:g}")

    def matches(self, token: str) -> bool:
        """Return True when ``token`` satisfies this rule."""
        return (
            token.startswith(self.prefix)
            and len(token) >= self.min_length
            and shannon_entropy(token) >= self.min_entropy
        )


@dataclass(frozen=True)
class SecretFinding:
    """One token that matched a rule. ``column`` is 1-based."""

    line_number: int
    column: int
    rule: str
    token_length: int
    redacted_line: str


# Prefixes are assembled from parts so that this file holds no token-shaped literal.
DEFAULT_RULES: tuple[TokenRule, ...] = (
    TokenRule(name="aws-access-key-id", prefix="AK" + "IA", min_length=20),
    TokenRule(name="github-token", prefix="gh" + "p_", min_length=40),
    TokenRule(name="github-oauth-token", prefix="gh" + "o_", min_length=40),
    TokenRule(name="slack-token", prefix="xo" + "xb-", min_length=15),
    TokenRule(name="high-entropy-token", min_length=20, min_entropy=4.0),
)


def shannon_entropy(text: str) -> float:
    """Return the Shannon entropy of ``text`` in bits per character (0.0 if empty)."""
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    if not text:
        return 0.0
    total = len(text)
    return -sum((n / total) * math.log2(n / total) for n in Counter(text).values())


def _validate_rules(rules: Iterable[TokenRule]) -> tuple[TokenRule, ...]:
    if isinstance(rules, (str, bytes)) or not isinstance(rules, Iterable):
        raise TypeError("rules must be an iterable of TokenRule")
    checked = tuple(rules)
    for rule in checked:
        if not isinstance(rule, TokenRule):
            raise TypeError("every rule must be a TokenRule")
    seen: set[str] = set()
    for rule in checked:
        if rule.name in seen:
            raise ValueError(f"duplicate rule name: {rule.name!r}")
        seen.add(rule.name)
    return checked


def _validate_allowlist(allowlist: Iterable[str]) -> frozenset[str]:
    if isinstance(allowlist, (str, bytes)) or not isinstance(allowlist, Iterable):
        raise TypeError("allowlist must be an iterable of str")
    checked = tuple(allowlist)
    for item in checked:
        if not isinstance(item, str):
            raise TypeError("every allowlist entry must be a str")
    return frozenset(checked)


def _validate_lines(lines: Sequence[str]) -> tuple[str, ...]:
    if isinstance(lines, (str, bytes)) or not isinstance(lines, Sequence):
        raise TypeError("lines must be a sequence of str")
    checked = tuple(lines)
    for index, line in enumerate(checked, start=1):
        if not isinstance(line, str):
            raise TypeError(f"line {index} must be a str")
        if "\n" in line or "\r" in line:
            raise ValueError(f"line {index} must not contain a line break")
    return checked


def scan_lines(
    lines: Sequence[str],
    rules: Iterable[TokenRule] = DEFAULT_RULES,
    allowlist: Iterable[str] = (),
) -> list[SecretFinding]:
    """Return one finding per suspicious token, sorted by line, column and rule.

    ``lines`` is a sequence of single-line strings; line numbers start at 1.
    ``allowlist`` holds exact token values (fixtures) that are never reported.
    """
    checked_lines = _validate_lines(lines)
    checked_rules = _validate_rules(rules)
    allowed = _validate_allowlist(allowlist)

    findings: list[SecretFinding] = []
    for line_number, line in enumerate(checked_lines, start=1):
        spans: list[tuple[int, int, int, str]] = []  # (start, end, column, rule)
        for match in _TOKEN.finditer(line):
            token = match.group()
            if token in allowed:
                continue
            rule = next((r for r in checked_rules if r.matches(token)), None)
            if rule is None:
                continue
            spans.append((match.start(), match.end(), len(token), rule.name))
        if not spans:
            continue
        redacted = _redact(line, [(start, end) for start, end, _, _ in spans])
        findings.extend(
            SecretFinding(
                line_number=line_number,
                column=start + 1,
                rule=rule_name,
                token_length=length,
                redacted_line=redacted,
            )
            for start, _, length, rule_name in spans
        )
    findings.sort(key=lambda f: (f.line_number, f.column, f.rule))
    return findings


def _redact(line: str, spans: list[tuple[int, int]]) -> str:
    pieces: list[str] = []
    cursor = 0
    for start, end in spans:
        pieces.append(line[cursor:start])
        pieces.append(REDACTED)
        cursor = end
    pieces.append(line[cursor:])
    return "".join(pieces)


def scan_text(text: str, rules: Iterable[TokenRule] = DEFAULT_RULES, allowlist: Iterable[str] = ()) -> list[SecretFinding]:
    """Split ``text`` into lines (``\\n``, ``\\r\\n`` or ``\\r``) and scan them."""
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    if lines and lines[-1] == "" and text.endswith(("\n", "\r")):
        lines.pop()
    return scan_lines(lines, rules=rules, allowlist=allowlist)
