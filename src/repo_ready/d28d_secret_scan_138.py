"""Stdlib-only scanner for token-shaped credentials in lines of text.

A :class:`TokenRule` flags a candidate token when it starts with a literal
``prefix`` (if one is given), is at least ``min_length`` characters long and
has a Shannon entropy of at least ``min_entropy`` bits per character.

Candidate tokens are maximal runs of ``[A-Za-z0-9_\\-./+=~]``. Tokens listed in
an allowlist (for example test fixtures) are ignored. Findings never carry the
raw token: :class:`LineFinding` exposes a short preview and a redacted copy of
the line in which every reported token is replaced by its preview.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

TOKEN_RE = re.compile(r"[A-Za-z0-9_\-./+=~]+")
PREVIEW_PREFIX_CHARS = 4
PREVIEW_MASK = "****"


@dataclass(frozen=True)
class TokenRule:
    """A prefix and/or entropy pattern that marks a token as a credential.

    ``min_length`` is inclusive; ``min_entropy`` is in bits per character and
    defaults to ``0.0`` (no entropy requirement). A rule needs a non-empty
    ``prefix`` or a positive ``min_entropy``.
    """

    rule_id: str
    prefix: str = ""
    min_length: int = 8
    min_entropy: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.rule_id, str) or not self.rule_id.strip():
            raise ValueError("rule_id must be a non-empty string")
        if not isinstance(self.prefix, str):
            raise TypeError("prefix must be a string")
        if isinstance(self.min_length, bool) or not isinstance(self.min_length, int):
            raise TypeError("min_length must be an int")
        if self.min_length < 1:
            raise ValueError("min_length must be at least 1")
        if isinstance(self.min_entropy, bool) or not isinstance(self.min_entropy, (int, float)):
            raise TypeError("min_entropy must be a number")
        if not math.isfinite(self.min_entropy) or self.min_entropy < 0:
            raise ValueError("min_entropy must be a finite number >= 0")
        if not self.prefix and self.min_entropy <= 0:
            raise ValueError("a rule needs a prefix or a positive min_entropy")
        if any(not c.isascii() or not (c.isalnum() or c in "_-./+=~") for c in self.prefix):
            raise ValueError("prefix may only contain token characters")


@dataclass(frozen=True)
class LineFinding:
    """A credential-shaped token found on a 1-based line.

    ``column`` is the 1-based character column where the token starts.
    ``token_preview`` is a redacted form of the token; ``redacted_line`` is the
    whole line with every reported token replaced by its preview.
    """

    rule_id: str
    line_number: int
    column: int
    token_preview: str
    redacted_line: str


def shannon_entropy(value: str) -> float:
    """Return the Shannon entropy of ``value`` in bits per character (0.0 if empty)."""
    if not isinstance(value, str):
        raise TypeError("value must be a string")
    if not value:
        return 0.0
    total = len(value)
    return -sum(n / total * math.log2(n / total) for n in Counter(value).values())


def redact_token(token: str) -> str:
    """Keep a short prefix of ``token`` and append a fixed-width mask."""
    if not isinstance(token, str):
        raise TypeError("token must be a string")
    if not token:
        raise ValueError("token must be non-empty")
    return token[:PREVIEW_PREFIX_CHARS] + PREVIEW_MASK


def _validate_rules(rules: Sequence[TokenRule]) -> tuple[TokenRule, ...]:
    if isinstance(rules, (str, bytes)) or not isinstance(rules, Iterable):
        raise TypeError("rules must be a sequence of TokenRule")
    checked = tuple(rules)
    seen: set[str] = set()
    for rule in checked:
        if not isinstance(rule, TokenRule):
            raise TypeError("rules must contain only TokenRule instances")
        if rule.rule_id in seen:
            raise ValueError(f"duplicate rule_id: {rule.rule_id}")
        seen.add(rule.rule_id)
    return checked


def _validate_allowlist(allowlist: Iterable[str]) -> frozenset[str]:
    if isinstance(allowlist, (str, bytes)) or not isinstance(allowlist, Iterable):
        raise TypeError("allowlist must be an iterable of strings")
    entries = set()
    for entry in allowlist:
        if not isinstance(entry, str):
            raise TypeError("allowlist entries must be strings")
        if not entry:
            raise ValueError("allowlist entries must be non-empty")
        entries.add(entry)
    return frozenset(entries)


def _matching_rule(token: str, rules: tuple[TokenRule, ...]) -> TokenRule | None:
    """Return the first rule (in given order) that flags ``token``, else ``None``."""
    for rule in rules:
        if not token.startswith(rule.prefix) or len(token) < rule.min_length:
            continue
        if shannon_entropy(token) >= rule.min_entropy:
            return rule
    return None


def scan_line(
    text: str,
    line_number: int,
    rules: Sequence[TokenRule],
    allowlist: Iterable[str] = (),
) -> list[LineFinding]:
    """Return findings for one line, ordered by column.

    ``line_number`` is 1-based. Tokens equal to an allowlist entry are ignored.
    Raises :class:`TypeError` / :class:`ValueError` for malformed arguments.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if isinstance(line_number, bool) or not isinstance(line_number, int):
        raise TypeError("line_number must be an int")
    if line_number < 1:
        raise ValueError("line_number must be at least 1")
    checked_rules = _validate_rules(rules)
    allowed = _validate_allowlist(allowlist)

    flagged: list[tuple[int, int, str, str, str]] = []
    for found in TOKEN_RE.finditer(text):
        token = found.group()
        if token in allowed:
            continue
        rule = _matching_rule(token, checked_rules)
        if rule is None:
            continue
        flagged.append((found.start(), found.end(), rule.rule_id, token, redact_token(token)))

    if not flagged:
        return []

    pieces: list[str] = []
    cursor = 0
    for start, end, _rule_id, _token, preview in flagged:
        pieces.append(text[cursor:start])
        pieces.append(preview)
        cursor = end
    pieces.append(text[cursor:])
    redacted = "".join(pieces)

    return [
        LineFinding(rule_id, line_number, start + 1, preview, redacted)
        for start, _end, rule_id, _token, preview in flagged
    ]


def scan_lines(
    lines: Sequence[str],
    rules: Sequence[TokenRule],
    allowlist: Iterable[str] = (),
) -> list[LineFinding]:
    """Scan ``lines`` (numbered from 1) and return findings in line/column order.

    Raises :class:`TypeError` if ``lines`` is a string or contains non-strings.
    An empty sequence of lines or of rules yields no findings.
    """
    if isinstance(lines, (str, bytes)) or not isinstance(lines, Sequence):
        raise TypeError("lines must be a sequence of strings")
    checked_rules = _validate_rules(rules)
    allowed = _validate_allowlist(allowlist)
    findings: list[LineFinding] = []
    for index, text in enumerate(lines, start=1):
        if not isinstance(text, str):
            raise TypeError(f"line {index} is not a string")
        findings.extend(scan_line(text, index, checked_rules, allowed))
    return findings
