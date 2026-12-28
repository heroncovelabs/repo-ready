"""Line-oriented secret scanner using prefix and entropy token patterns.

``scan_lines`` splits every line into tokens (maximal runs of
:data:`TOKEN_CHARS`, which excludes ``=`` so ``key=value`` assignments split
into separate tokens) and checks each token against a set of
:class:`TokenPattern` rules. A token matches a pattern when it starts with the
pattern's prefix, is at least ``min_length`` characters long and the part after
the prefix reaches ``min_entropy`` bits of Shannon entropy per character.
When several patterns match one token, the one with the longest prefix wins
(ties broken by name), so every token yields at most one finding.

Tokens listed in the allowlist (known test fixtures) are never reported.
Reports only expose redacted text: each matched token is replaced by its
prefix followed by :data:`REDACTION_MASK`.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

TOKEN_CHARS = "A-Za-z0-9_+/.-"
REDACTION_MASK = "****"
MAX_ENTROPY = 8.0

_TOKEN_RE = re.compile(f"[{TOKEN_CHARS}]+")
_NAME_RE = re.compile(r"[a-z][a-z0-9_]*")


class SecretScanError(ValueError):
    """Raised when scanner inputs are malformed."""


@dataclass(frozen=True)
class TokenPattern:
    """A rule matching tokens by prefix, minimum length and entropy."""

    name: str
    prefix: str
    min_length: int
    min_entropy: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not _NAME_RE.fullmatch(self.name):
            raise SecretScanError(f"pattern name must be a lowercase identifier: {self.name!r}")
        if not isinstance(self.prefix, str) or not _TOKEN_RE.fullmatch(self.prefix):
            raise SecretScanError(f"pattern {self.name}: prefix must be non-empty token characters")
        if isinstance(self.min_length, bool) or not isinstance(self.min_length, int):
            raise SecretScanError(f"pattern {self.name}: min_length must be an int")
        if self.min_length <= len(self.prefix):
            raise SecretScanError(f"pattern {self.name}: min_length must exceed the prefix length")
        if isinstance(self.min_entropy, bool) or not isinstance(self.min_entropy, (int, float)):
            raise SecretScanError(f"pattern {self.name}: min_entropy must be a number")
        if not 0.0 <= self.min_entropy <= MAX_ENTROPY:
            raise SecretScanError(f"pattern {self.name}: min_entropy must be within 0..{MAX_ENTROPY}")

    def matches(self, token: str) -> bool:
        """Return whether ``token`` satisfies this pattern."""
        return (
            token.startswith(self.prefix)
            and len(token) >= self.min_length
            and shannon_entropy(token[len(self.prefix) :]) >= self.min_entropy
        )


@dataclass(frozen=True)
class Finding:
    """A matched token; ``column`` is 1-based and ``redacted`` hides the secret."""

    pattern: str
    column: int
    length: int
    redacted: str


@dataclass(frozen=True)
class LineReport:
    """All findings on one line (1-based ``line_number``) plus the redacted line."""

    line_number: int
    redacted_line: str
    findings: tuple[Finding, ...]


DEFAULT_PATTERNS: tuple[TokenPattern, ...] = (
    TokenPattern("aws_access_key", "AKIA", 20, 3.0),
    TokenPattern("github_pat", "ghp_", 40, 3.5),
    TokenPattern("slack_token", "xoxb-", 24, 3.0),
    TokenPattern("stripe_live_key", "sk_live_", 32, 3.5),
)


def shannon_entropy(value: str) -> float:
    """Return the Shannon entropy of ``value`` in bits per character."""
    if not value:
        return 0.0
    total = len(value)
    return -sum(n / total * math.log2(n / total) for n in Counter(value).values())


def scan_lines(
    lines: Sequence[str],
    patterns: Sequence[TokenPattern] = DEFAULT_PATTERNS,
    allowlist: Iterable[str] = (),
) -> list[LineReport]:
    """Return one report per line containing findings, ordered by line number.

    Findings within a line are ordered by column. Raises
    :class:`SecretScanError` for malformed lines, patterns or allowlist entries.
    """
    _validate_lines(lines)
    ranked = _rank_patterns(patterns)
    allowed = _validate_allowlist(allowlist)

    reports: list[LineReport] = []
    for line_number, line in enumerate(lines, start=1):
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
            redacted = pattern.prefix + REDACTION_MASK
            findings.append(Finding(pattern.name, found.start() + 1, len(token), redacted))
            pieces.append(line[cursor : found.start()])
            pieces.append(redacted)
            cursor = found.end()
        if findings:
            pieces.append(line[cursor:])
            reports.append(LineReport(line_number, "".join(pieces), tuple(findings)))
    return reports


def _validate_lines(lines: Sequence[str]) -> None:
    if isinstance(lines, (str, bytes)) or not isinstance(lines, Sequence):
        raise SecretScanError("lines must be a sequence of strings")
    for index, line in enumerate(lines, start=1):
        if not isinstance(line, str):
            raise SecretScanError(f"line {index} is not a string: {type(line).__name__}")
        if "\n" in line or "\r" in line:
            raise SecretScanError(f"line {index} contains a line break")


def _rank_patterns(patterns: Sequence[TokenPattern]) -> list[TokenPattern]:
    """Validate ``patterns`` and order them longest prefix first, then by name."""
    if isinstance(patterns, (str, bytes)) or not isinstance(patterns, Sequence):
        raise SecretScanError("patterns must be a sequence of TokenPattern")
    if not patterns:
        raise SecretScanError("at least one pattern is required")
    names: set[str] = set()
    for pattern in patterns:
        if not isinstance(pattern, TokenPattern):
            raise SecretScanError(f"not a TokenPattern: {pattern!r}")
        if pattern.name in names:
            raise SecretScanError(f"duplicate pattern name: {pattern.name}")
        names.add(pattern.name)
    return sorted(patterns, key=lambda p: (-len(p.prefix), p.name))


def _validate_allowlist(allowlist: Iterable[str]) -> frozenset[str]:
    if isinstance(allowlist, (str, bytes)):
        raise SecretScanError("allowlist must be an iterable of strings, not a string")
    try:
        entries = list(allowlist)
    except TypeError as exc:
        raise SecretScanError("allowlist must be an iterable of strings") from exc
    for entry in entries:
        if not isinstance(entry, str) or not entry:
            raise SecretScanError(f"allowlist entries must be non-empty strings: {entry!r}")
    return frozenset(entries)
