"""Line-oriented secret scanner with prefix/entropy token patterns (variant d28d-038).

Each line is split into tokens: maximal runs of ``A-Z a-z 0-9 _ - + /``.
A token matches a :class:`TokenPattern` when it starts with the pattern's
``prefix``, is at least ``min_length`` characters long, and the Shannon
entropy of the part after the prefix reaches ``min_entropy`` bits per
character. A pattern with an empty prefix is a pure entropy rule.

Tokens listed in the allowlist (known test fixtures) are never reported.
When several patterns match one token, the one with the longest prefix wins,
ties broken by pattern name, so every token yields at most one finding.

Reports never carry a raw secret: matched tokens are replaced by their
(non-secret) prefix followed by :data:`REDACTION_MASK`.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

REDACTION_MASK = "****"

_TOKEN_RE = re.compile(r"[A-Za-z0-9_\-+/]+")
_PATTERN_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")


class SecretScanError(ValueError):
    """Raised for invalid patterns, allowlists or line records."""


@dataclass(frozen=True)
class TokenPattern:
    """A token rule: required ``prefix``, minimum length and body entropy."""

    name: str
    prefix: str
    min_length: int
    min_entropy: float

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not _PATTERN_NAME_RE.match(self.name):
            raise SecretScanError("pattern name must be a lowercase identifier")
        if not isinstance(self.prefix, str) or (self.prefix and not _TOKEN_RE.fullmatch(self.prefix)):
            raise SecretScanError(f"pattern {self.name!r}: prefix must contain only token characters")
        if isinstance(self.min_length, bool) or not isinstance(self.min_length, int):
            raise SecretScanError(f"pattern {self.name!r}: min_length must be an int")
        if self.min_length <= len(self.prefix):
            raise SecretScanError(f"pattern {self.name!r}: min_length must exceed the prefix length")
        if isinstance(self.min_entropy, bool) or not isinstance(self.min_entropy, (int, float)):
            raise SecretScanError(f"pattern {self.name!r}: min_entropy must be a number")
        if not math.isfinite(self.min_entropy) or self.min_entropy < 0:
            raise SecretScanError(f"pattern {self.name!r}: min_entropy must be finite and >= 0")

    def matches(self, token: str) -> bool:
        """Return whether ``token`` satisfies this pattern."""
        if len(token) < self.min_length or not token.startswith(self.prefix):
            return False
        return shannon_entropy(token[len(self.prefix) :]) >= self.min_entropy


@dataclass(frozen=True)
class Finding:
    """A matched token; ``column`` is 1-based and ``preview`` is redacted."""

    line_number: int
    column: int
    pattern: str
    preview: str


@dataclass(frozen=True)
class LineReport:
    """A line with at least one finding, with every matched token redacted."""

    line_number: int
    redacted_line: str
    findings: tuple[Finding, ...]


DEFAULT_PATTERNS: tuple[TokenPattern, ...] = (
    TokenPattern("aws_access_key", "AKIA", 20, 3.0),
    TokenPattern("github_token", "ghp_", 40, 3.5),
    TokenPattern("slack_token", "xoxb-", 24, 3.0),
    TokenPattern("high_entropy", "", 32, 4.5),
)


def scan_lines(
    lines: Sequence[str],
    patterns: Sequence[TokenPattern] = DEFAULT_PATTERNS,
    allowlist: Iterable[str] = (),
) -> tuple[LineReport, ...]:
    """Scan ``lines`` and return reports for lines with findings, in line order.

    ``lines`` must be a sequence of strings without line terminators; line
    numbers are 1-based positions in it. Raises :class:`SecretScanError` for
    malformed input; error messages never echo line contents.
    """
    checked_lines = _validate_lines(lines)
    ranked = _rank_patterns(patterns)
    allowed = _validate_allowlist(allowlist)

    reports: list[LineReport] = []
    for line_number, line in enumerate(checked_lines, start=1):
        findings: list[Finding] = []
        pieces: list[str] = []
        cursor = 0
        for found in _TOKEN_RE.finditer(line):
            token = found.group()
            if token in allowed:
                continue
            pattern = next((p for p in ranked if p.matches(token)), None)
            if pattern is None:
                continue
            preview = pattern.prefix + REDACTION_MASK
            findings.append(Finding(line_number, found.start() + 1, pattern.name, preview))
            pieces.append(line[cursor : found.start()])
            pieces.append(preview)
            cursor = found.end()
        if findings:
            pieces.append(line[cursor:])
            reports.append(LineReport(line_number, "".join(pieces), tuple(findings)))
    return tuple(reports)


def shannon_entropy(value: str) -> float:
    """Return the Shannon entropy of ``value`` in bits per character."""
    if not value:
        return 0.0
    total = len(value)
    return -sum(n / total * math.log2(n / total) for n in Counter(value).values())


def _validate_lines(lines: Sequence[str]) -> Sequence[str]:
    if isinstance(lines, (str, bytes)) or not isinstance(lines, Sequence):
        raise SecretScanError("lines must be a sequence of strings")
    for index, line in enumerate(lines, start=1):
        if not isinstance(line, str):
            raise SecretScanError(f"line {index} is not a string")
        if "\n" in line or "\r" in line:
            raise SecretScanError(f"line {index} contains a line terminator")
    return lines


def _rank_patterns(patterns: Sequence[TokenPattern]) -> tuple[TokenPattern, ...]:
    """Validate ``patterns`` and order them most specific (longest prefix) first."""
    if isinstance(patterns, (str, bytes)) or not isinstance(patterns, Sequence):
        raise SecretScanError("patterns must be a sequence of TokenPattern")
    if not patterns:
        raise SecretScanError("at least one pattern is required")
    if not all(isinstance(p, TokenPattern) for p in patterns):
        raise SecretScanError("patterns must be a sequence of TokenPattern")
    names = [p.name for p in patterns]
    if len(set(names)) != len(names):
        raise SecretScanError("pattern names must be unique")
    return tuple(sorted(patterns, key=lambda p: (-len(p.prefix), p.name)))


def _validate_allowlist(allowlist: Iterable[str]) -> frozenset[str]:
    if isinstance(allowlist, (str, bytes)) or not isinstance(allowlist, Iterable):
        raise SecretScanError("allowlist must be an iterable of tokens")
    entries = tuple(allowlist)
    for entry in entries:
        if not isinstance(entry, str) or not _TOKEN_RE.fullmatch(entry):
            raise SecretScanError("allowlist entries must be non-empty tokens")
    return frozenset(entries)
