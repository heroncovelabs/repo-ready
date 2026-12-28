"""Scan text lines for prefix/entropy secret tokens (variant d28d-048).

A *token* is a maximal run of characters from ``[A-Za-z0-9_+/-]``, so ``=`` in
assignments separates tokens. A token matches a :class:`TokenPattern` when it
starts with the pattern's prefix, is at least ``min_length`` characters long,
and the Shannon entropy of the part after the prefix reaches ``min_entropy``
bits per character. Each token is attributed to the first matching pattern in
the order given.

Tokens listed in the allowlist (known test fixtures) are never reported.
:func:`scan_lines` returns one :class:`LineReport` per line with findings, in
line order; reports only ever carry redacted text, never the raw secret.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

REDACTION_MASK = "[REDACTED]"

_TOKEN_RE = re.compile(r"[A-Za-z0-9_+/-]+")
_NAME_RE = re.compile(r"[a-z][a-z0-9_]*")


class SecretScanError(ValueError):
    """Raised when scan inputs are malformed."""


def shannon_entropy(text: str) -> float:
    """Return the Shannon entropy of ``text`` in bits per character (0.0 if empty)."""
    if not text:
        return 0.0
    total = len(text)
    return -sum((n / total) * math.log2(n / total) for n in Counter(text).values())


@dataclass(frozen=True)
class TokenPattern:
    """A secret token rule: a literal prefix plus length and entropy floors."""

    name: str
    prefix: str
    min_length: int
    min_entropy: float

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not _NAME_RE.fullmatch(self.name):
            raise SecretScanError(f"pattern name must be a snake_case identifier: {self.name!r}")
        if not isinstance(self.prefix, str) or not _TOKEN_RE.fullmatch(self.prefix):
            raise SecretScanError(f"pattern {self.name!r}: prefix must be non-empty token characters")
        if isinstance(self.min_length, bool) or not isinstance(self.min_length, int):
            raise SecretScanError(f"pattern {self.name!r}: min_length must be an int")
        if self.min_length <= len(self.prefix):
            raise SecretScanError(f"pattern {self.name!r}: min_length must exceed the prefix length")
        if isinstance(self.min_entropy, bool) or not isinstance(self.min_entropy, (int, float)):
            raise SecretScanError(f"pattern {self.name!r}: min_entropy must be a number")
        if not math.isfinite(self.min_entropy) or self.min_entropy < 0:
            raise SecretScanError(f"pattern {self.name!r}: min_entropy must be finite and >= 0")

    def matches(self, token: str) -> bool:
        """Return True if ``token`` satisfies this pattern."""
        return (
            token.startswith(self.prefix)
            and len(token) >= self.min_length
            and shannon_entropy(token[len(self.prefix) :]) >= self.min_entropy
        )


DEFAULT_PATTERNS: tuple[TokenPattern, ...] = (
    TokenPattern("aws_access_key", "AKIA", 20, 3.0),
    TokenPattern("github_pat", "ghp_", 40, 3.5),
    TokenPattern("slack_bot_token", "xoxb-", 30, 3.0),
)


@dataclass(frozen=True)
class Finding:
    """A matched token: 1-based position, pattern name and redacted form."""

    line_number: int
    column: int
    pattern: str
    redacted: str


@dataclass(frozen=True)
class LineReport:
    """A line containing findings, with every matched token redacted."""

    line_number: int
    redacted_line: str
    findings: tuple[Finding, ...]


def _validate_patterns(patterns: Sequence[TokenPattern]) -> tuple[TokenPattern, ...]:
    if isinstance(patterns, (str, bytes)) or not isinstance(patterns, Sequence):
        raise SecretScanError("patterns must be a sequence of TokenPattern")
    if not patterns:
        raise SecretScanError("patterns must not be empty")
    seen: set[str] = set()
    for pattern in patterns:
        if not isinstance(pattern, TokenPattern):
            raise SecretScanError(f"pattern must be a TokenPattern, got {type(pattern).__name__}")
        if pattern.name in seen:
            raise SecretScanError(f"duplicate pattern name: {pattern.name!r}")
        seen.add(pattern.name)
    return tuple(patterns)


def _validate_allowlist(allowlist: Iterable[str]) -> frozenset[str]:
    if isinstance(allowlist, (str, bytes)) or not isinstance(allowlist, Iterable):
        raise SecretScanError("allowlist must be an iterable of strings")
    entries = list(allowlist)
    for entry in entries:
        if not isinstance(entry, str) or not entry:
            raise SecretScanError(f"allowlist entries must be non-empty strings: {entry!r}")
    return frozenset(entries)


def _validate_lines(lines: Sequence[str]) -> tuple[str, ...]:
    if isinstance(lines, (str, bytes)) or not isinstance(lines, Sequence):
        raise SecretScanError("lines must be a sequence of strings")
    for index, line in enumerate(lines, start=1):
        if not isinstance(line, str):
            raise SecretScanError(f"line {index} must be a str, got {type(line).__name__}")
        if "\n" in line or "\r" in line:
            raise SecretScanError(f"line {index} must not contain line breaks")
    return tuple(lines)


def scan_lines(
    lines: Sequence[str],
    patterns: Sequence[TokenPattern] = DEFAULT_PATTERNS,
    allowlist: Iterable[str] = (),
) -> tuple[LineReport, ...]:
    """Scan ``lines`` and return a redacted report for each line with findings."""
    checked_lines = _validate_lines(lines)
    checked_patterns = _validate_patterns(patterns)
    allowed = _validate_allowlist(allowlist)

    reports: list[LineReport] = []
    for line_number, line in enumerate(checked_lines, start=1):
        findings: list[Finding] = []
        pieces: list[str] = []
        cursor = 0
        for match in _TOKEN_RE.finditer(line):
            token = match.group()
            if token in allowed:
                continue
            pattern = next((p for p in checked_patterns if p.matches(token)), None)
            if pattern is None:
                continue
            redacted = pattern.prefix + REDACTION_MASK
            findings.append(Finding(line_number, match.start() + 1, pattern.name, redacted))
            pieces.append(line[cursor : match.start()])
            pieces.append(redacted)
            cursor = match.end()
        if findings:
            pieces.append(line[cursor:])
            reports.append(LineReport(line_number, "".join(pieces), tuple(findings)))
    return tuple(reports)
