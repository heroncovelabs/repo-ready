"""Line-oriented secret scanner using prefix and entropy token patterns (variant d28d-108).

Each line is split into tokens made of :data:`TOKEN_CHARS` with optional
trailing ``=`` padding. A token matches a :class:`TokenPattern` when it
starts with the pattern's prefix, is at least
``min_length`` characters long, and the part after the prefix reaches
``min_entropy`` bits of Shannon entropy per character. When several patterns
match the same token, the one with the longest prefix wins (ties broken by
name). Tokens listed in the allowlist, such as known test fixtures, are never
reported.

:func:`scan_lines` returns one :class:`LineReport` per line with findings, in
line order. Reports never carry the raw secret: each matched token is replaced
in ``redacted_line`` by its prefix followed by :data:`REDACTION_MASK`.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

REDACTION_MASK = "****"
TOKEN_CHARS = "A-Za-z0-9_+/-"
MAX_MIN_LENGTH = 512
MAX_MIN_ENTROPY = 8.0

# ``=`` is only allowed as trailing base64 padding so ``key=value`` splits in two.
_TOKEN_RE = re.compile(f"[{TOKEN_CHARS}]+=*")
_NAME_RE = re.compile(r"[a-z][a-z0-9_]*")


@dataclass(frozen=True)
class TokenPattern:
    """A token rule: a literal ``prefix`` plus minimum length and body entropy."""

    name: str
    prefix: str
    min_length: int
    min_entropy: float

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not _NAME_RE.fullmatch(self.name):
            raise ValueError(f"pattern name must match {_NAME_RE.pattern}: {self.name!r}")
        if not isinstance(self.prefix, str) or not _TOKEN_RE.fullmatch(self.prefix):
            raise ValueError(f"pattern prefix must be non-empty token characters: {self.prefix!r}")
        if not isinstance(self.min_length, int) or isinstance(self.min_length, bool):
            raise TypeError(f"min_length must be an int: {self.min_length!r}")
        if not len(self.prefix) < self.min_length <= MAX_MIN_LENGTH:
            raise ValueError(
                f"min_length must exceed the prefix length and be at most {MAX_MIN_LENGTH}: "
                f"{self.min_length}"
            )
        if not isinstance(self.min_entropy, (int, float)) or isinstance(self.min_entropy, bool):
            raise TypeError(f"min_entropy must be a number: {self.min_entropy!r}")
        if not 0.0 <= self.min_entropy <= MAX_MIN_ENTROPY:
            raise ValueError(f"min_entropy must be within [0, {MAX_MIN_ENTROPY}]: {self.min_entropy}")


@dataclass(frozen=True)
class Finding:
    """A matched token located by 1-based ``column``; the secret itself is not kept."""

    pattern: str
    column: int
    length: int


@dataclass(frozen=True)
class LineReport:
    """Findings on a 1-based ``line_number`` with every matched token redacted."""

    line_number: int
    redacted_line: str
    findings: tuple[Finding, ...]


DEFAULT_PATTERNS: tuple[TokenPattern, ...] = (
    TokenPattern("aws_access_key", "AKIA", 20, 3.0),
    TokenPattern("github_token", "ghp_", 40, 3.5),
    TokenPattern("stripe_live_key", "sk_live_", 32, 3.5),
)


def scan_lines(
    lines: Sequence[str],
    patterns: Sequence[TokenPattern] = DEFAULT_PATTERNS,
    allowlist: Iterable[str] = (),
) -> tuple[LineReport, ...]:
    """Return a report for each line in ``lines`` that holds a non-allowlisted secret.

    Raises :class:`TypeError` for wrongly typed arguments and :class:`ValueError`
    for lines containing line breaks, duplicate pattern names or prefixes, and
    empty or whitespace-containing allowlist entries.
    """
    checked_lines = _validate_lines(lines)
    ordered_patterns = _validate_patterns(patterns)
    allowed = _validate_allowlist(allowlist)

    reports: list[LineReport] = []
    for line_number, line in enumerate(checked_lines, start=1):
        report = _scan_line(line_number, line, ordered_patterns, allowed)
        if report is not None:
            reports.append(report)
    return tuple(reports)


def shannon_entropy(value: str) -> float:
    """Return the Shannon entropy of ``value`` in bits per character (0.0 if empty)."""
    if not isinstance(value, str):
        raise TypeError(f"value must be a str: {value!r}")
    if not value:
        return 0.0
    total = len(value)
    return -sum(n / total * math.log2(n / total) for n in Counter(value).values())


def _scan_line(
    line_number: int,
    line: str,
    patterns: tuple[TokenPattern, ...],
    allowed: frozenset[str],
) -> LineReport | None:
    findings: list[Finding] = []
    pieces: list[str] = []
    cursor = 0
    for found in _TOKEN_RE.finditer(line):
        token = found.group()
        if token in allowed:
            continue
        pattern = _match_token(token, patterns)
        if pattern is None:
            continue
        findings.append(Finding(pattern.name, found.start() + 1, len(token)))
        pieces.append(line[cursor : found.start()])
        pieces.append(pattern.prefix + REDACTION_MASK)
        cursor = found.end()
    if not findings:
        return None
    pieces.append(line[cursor:])
    return LineReport(line_number, "".join(pieces), tuple(findings))


def _match_token(token: str, patterns: tuple[TokenPattern, ...]) -> TokenPattern | None:
    """Return the first matching pattern; ``patterns`` is ordered longest prefix first."""
    for pattern in patterns:
        if (
            token.startswith(pattern.prefix)
            and len(token) >= pattern.min_length
            and shannon_entropy(token[len(pattern.prefix) :]) >= pattern.min_entropy
        ):
            return pattern
    return None


def _validate_lines(lines: Sequence[str]) -> tuple[str, ...]:
    if isinstance(lines, (str, bytes)) or not isinstance(lines, Sequence):
        raise TypeError("lines must be a sequence of str, not a single string")
    for index, line in enumerate(lines, start=1):
        if not isinstance(line, str):
            raise TypeError(f"line {index} must be a str: {line!r}")
        if "\n" in line or "\r" in line:
            raise ValueError(f"line {index} must not contain line breaks")
    return tuple(lines)


def _validate_patterns(patterns: Sequence[TokenPattern]) -> tuple[TokenPattern, ...]:
    if isinstance(patterns, (str, bytes)) or not isinstance(patterns, Sequence):
        raise TypeError("patterns must be a sequence of TokenPattern")
    names: set[str] = set()
    prefixes: set[str] = set()
    for pattern in patterns:
        if not isinstance(pattern, TokenPattern):
            raise TypeError(f"pattern must be a TokenPattern: {pattern!r}")
        if pattern.name in names:
            raise ValueError(f"duplicate pattern name: {pattern.name}")
        if pattern.prefix in prefixes:
            raise ValueError(f"duplicate pattern prefix: {pattern.prefix}")
        names.add(pattern.name)
        prefixes.add(pattern.prefix)
    return tuple(sorted(patterns, key=lambda p: (-len(p.prefix), p.name)))


def _validate_allowlist(allowlist: Iterable[str]) -> frozenset[str]:
    if isinstance(allowlist, (str, bytes)) or not isinstance(allowlist, Iterable):
        raise TypeError("allowlist must be an iterable of str, not a single string")
    entries = tuple(allowlist)
    for entry in entries:
        if not isinstance(entry, str):
            raise TypeError(f"allowlist entry must be a str: {entry!r}")
        if not entry or any(ch.isspace() for ch in entry):
            raise ValueError(f"allowlist entry must be non-empty without whitespace: {entry!r}")
    return frozenset(entries)
