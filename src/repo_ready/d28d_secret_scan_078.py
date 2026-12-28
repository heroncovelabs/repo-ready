"""Line-oriented secret scanner using prefix/entropy token patterns (variant d28d-078).

Each line is split into tokens: maximal runs of :data:`TOKEN_CHARS`. A token
matches a :class:`TokenPattern` when it starts with the pattern's ``prefix``,
the remaining body is at least ``min_length`` characters long, and the body's
Shannon entropy reaches ``min_entropy`` bits per character. Patterns are tried
in the order given and the first match wins, so every token is reported at
most once.

Tokens listed in the allowlist (known test fixtures, for example) are never
reported. Reports never carry a raw secret: matched tokens are replaced by
their pattern prefix followed by :data:`REDACTION_MASK`.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

TOKEN_CHARS = "A-Za-z0-9_+/-"  # "=" splits tokens so ``NAME=value`` assignments separate
REDACTION_MASK = "****"

_TOKEN_RE = re.compile(f"[{TOKEN_CHARS}]+")
_NAME_RE = re.compile(r"[a-z][a-z0-9_]*")


class SecretScanError(ValueError):
    """Raised when scanner inputs are malformed."""


@dataclass(frozen=True)
class TokenPattern:
    """A token rule: a literal ``prefix`` followed by a long, high-entropy body.

    An empty ``prefix`` turns the pattern into a pure entropy rule.
    """

    name: str
    prefix: str
    min_length: int
    min_entropy: float

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not _NAME_RE.fullmatch(self.name):
            raise SecretScanError(f"pattern name must be a lowercase identifier: {self.name!r}")
        if not isinstance(self.prefix, str) or (
            self.prefix and not _TOKEN_RE.fullmatch(self.prefix)
        ):
            raise SecretScanError(f"pattern {self.name}: prefix must consist of token characters")
        if (
            not isinstance(self.min_length, int)
            or isinstance(self.min_length, bool)
            or self.min_length < 1
        ):
            raise SecretScanError(f"pattern {self.name}: min_length must be a positive integer")
        if (
            not isinstance(self.min_entropy, (int, float))
            or isinstance(self.min_entropy, bool)
            or not math.isfinite(self.min_entropy)
            or self.min_entropy < 0
        ):
            raise SecretScanError(
                f"pattern {self.name}: min_entropy must be a finite non-negative number"
            )

    def matches(self, token: str) -> bool:
        """Return whether ``token`` satisfies this pattern's prefix, length and entropy."""
        if not token.startswith(self.prefix):
            return False
        body = token[len(self.prefix) :]
        return len(body) >= self.min_length and shannon_entropy(body) >= self.min_entropy


@dataclass(frozen=True)
class Finding:
    """A detected token; ``column`` is 1-based and ``preview`` is redacted."""

    pattern: str
    column: int
    preview: str


@dataclass(frozen=True)
class LineReport:
    """A line with at least one finding, rendered with every finding redacted.

    ``line_number`` is 1-based and ``findings`` are ordered by column.
    """

    line_number: int
    redacted: str
    findings: tuple[Finding, ...]


def scan_lines(
    lines: Sequence[str],
    patterns: Sequence[TokenPattern],
    allowlist: Iterable[str] = (),
) -> tuple[LineReport, ...]:
    """Scan ``lines`` and return reports for lines with findings, in line order.

    Raises :class:`SecretScanError` if ``lines`` is not a list or tuple of
    single-line strings, ``patterns`` is empty, contains non-patterns or
    duplicate names, or ``allowlist`` holds anything but non-empty tokens.
    """
    checked_lines = _validate_lines(lines)
    checked_patterns = _validate_patterns(patterns)
    allowed = _validate_allowlist(allowlist)

    reports: list[LineReport] = []
    for line_number, line in enumerate(checked_lines, start=1):
        report = _scan_line(line_number, line, checked_patterns, allowed)
        if report is not None:
            reports.append(report)
    return tuple(reports)


def shannon_entropy(value: str) -> float:
    """Return the Shannon entropy of ``value`` in bits per character (0.0 if empty)."""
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
        pattern = next((p for p in patterns if p.matches(token)), None)
        if pattern is None:
            continue
        preview = pattern.prefix + REDACTION_MASK
        findings.append(Finding(pattern.name, found.start() + 1, preview))
        pieces.append(line[cursor : found.start()])
        pieces.append(preview)
        cursor = found.end()
    if not findings:
        return None
    pieces.append(line[cursor:])
    return LineReport(line_number, "".join(pieces), tuple(findings))


def _validate_lines(lines: Sequence[str]) -> tuple[str, ...]:
    if not isinstance(lines, (list, tuple)):
        raise SecretScanError("lines must be a list or tuple of strings")
    for index, line in enumerate(lines):
        if not isinstance(line, str):
            raise SecretScanError(f"line {index + 1} is not a string")
        if "\n" in line or "\r" in line:
            raise SecretScanError(f"line {index + 1} contains a line break")
    return tuple(lines)


def _validate_patterns(patterns: Sequence[TokenPattern]) -> tuple[TokenPattern, ...]:
    if not isinstance(patterns, (list, tuple)) or not patterns:
        raise SecretScanError("patterns must be a non-empty list or tuple")
    seen: set[str] = set()
    for pattern in patterns:
        if not isinstance(pattern, TokenPattern):
            raise SecretScanError(f"not a TokenPattern: {type(pattern).__name__}")
        if pattern.name in seen:
            raise SecretScanError(f"duplicate pattern name: {pattern.name}")
        seen.add(pattern.name)
    return tuple(patterns)


def _validate_allowlist(allowlist: Iterable[str]) -> frozenset[str]:
    if isinstance(allowlist, str) or not isinstance(allowlist, Iterable):
        raise SecretScanError("allowlist must be a non-string iterable of tokens")
    entries = list(allowlist)
    for index, entry in enumerate(entries):
        if not isinstance(entry, str) or not _TOKEN_RE.fullmatch(entry):
            raise SecretScanError(f"allowlist entry {index + 1} is not a token")
    return frozenset(entries)
