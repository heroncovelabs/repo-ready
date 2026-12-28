"""Scan text lines for credential-like tokens (secret_scan variant d28d-008).

A line is split into tokens: maximal runs of :data:`TOKEN_CHARS`. Each token is
checked against the given :class:`TokenPattern` objects in order; the first
pattern whose prefix starts the token, whose remaining body is long enough and
whose body reaches the pattern's Shannon entropy threshold claims it. Tokens
listed in the allowlist (known test fixtures) are never reported.

Reports never carry the raw secret: each flagged token is replaced in the
line by its non-secret prefix followed by :data:`REDACTION_MASK`.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

REDACTION_MASK = "****"
TOKEN_CHARS = "A-Za-z0-9_\\-+/=."

_TOKEN_RE = re.compile(f"[{TOKEN_CHARS}]+")
_NAME_RE = re.compile(r"[a-z][a-z0-9_]*")
_PREFIX_RE = re.compile(f"[{TOKEN_CHARS}]*")


class SecretScanError(ValueError):
    """Raised when patterns, lines or the allowlist are malformed."""


@dataclass(frozen=True)
class TokenPattern:
    """A credential shape: a literal prefix plus a high-entropy body.

    ``prefix`` may be empty, in which case the whole token is the body.
    ``min_body_length`` is the minimum number of characters after the prefix
    and ``min_entropy`` the minimum Shannon entropy of the body, in bits per
    character.
    """

    name: str
    prefix: str
    min_body_length: int
    min_entropy: float

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not _NAME_RE.fullmatch(self.name):
            raise SecretScanError(f"pattern name must match [a-z][a-z0-9_]*: {self.name!r}")
        if not isinstance(self.prefix, str) or not _PREFIX_RE.fullmatch(self.prefix):
            raise SecretScanError(f"pattern prefix must only use token characters: {self.prefix!r}")
        if (
            isinstance(self.min_body_length, bool)
            or not isinstance(self.min_body_length, int)
            or self.min_body_length < 1
        ):
            raise SecretScanError(f"min_body_length must be a positive int: {self.min_body_length!r}")
        if (
            isinstance(self.min_entropy, bool)
            or not isinstance(self.min_entropy, (int, float))
            or not math.isfinite(self.min_entropy)
            or self.min_entropy < 0
        ):
            raise SecretScanError(f"min_entropy must be a finite number >= 0: {self.min_entropy!r}")

    def matches(self, token: str) -> bool:
        """Return whether ``token`` has this pattern's prefix, length and entropy."""
        if not token.startswith(self.prefix):
            return False
        body = token[len(self.prefix) :]
        return len(body) >= self.min_body_length and shannon_entropy(body) >= self.min_entropy


@dataclass(frozen=True)
class Finding:
    """A flagged token: the pattern that claimed it and its 1-based column."""

    pattern: str
    column: int


@dataclass(frozen=True)
class LineReport:
    """A line holding at least one finding, with every flagged token redacted.

    ``line_number`` is 1-based and ``findings`` are ordered by column.
    """

    line_number: int
    redacted_line: str
    findings: tuple[Finding, ...]


def shannon_entropy(value: str) -> float:
    """Return the Shannon entropy of ``value`` in bits per character."""
    if not value:
        return 0.0
    total = len(value)
    return -sum(n / total * math.log2(n / total) for n in Counter(value).values())


def scan_lines(
    lines: Sequence[str],
    patterns: Sequence[TokenPattern],
    allowlist: Iterable[str] = (),
) -> list[LineReport]:
    """Return reports for the lines in ``lines`` that contain flagged tokens.

    Reports are ordered by line number. Lines without findings are omitted, so
    an empty ``lines`` yields an empty list. Raises :class:`SecretScanError`
    if ``lines`` is not a sequence of single-line strings, ``patterns`` is
    empty, holds non-patterns or duplicate names, or ``allowlist`` holds
    anything but non-empty strings.
    """
    checked_patterns = _validate_patterns(patterns)
    allowed = _validate_allowlist(allowlist)
    if isinstance(lines, (str, bytes)) or not isinstance(lines, Sequence):
        raise SecretScanError("lines must be a sequence of strings")

    reports: list[LineReport] = []
    for line_number, line in enumerate(lines, start=1):
        if not isinstance(line, str):
            raise SecretScanError(f"line {line_number} is not a string: {line!r}")
        if "\n" in line or "\r" in line:
            raise SecretScanError(f"line {line_number} contains a line break")
        report = _scan_line(line_number, line, checked_patterns, allowed)
        if report is not None:
            reports.append(report)
    return reports


def _validate_patterns(patterns: Sequence[TokenPattern]) -> tuple[TokenPattern, ...]:
    if isinstance(patterns, (str, bytes)) or not isinstance(patterns, Sequence):
        raise SecretScanError("patterns must be a sequence of TokenPattern")
    if not patterns:
        raise SecretScanError("at least one pattern is required")
    names: set[str] = set()
    for pattern in patterns:
        if not isinstance(pattern, TokenPattern):
            raise SecretScanError(f"not a TokenPattern: {pattern!r}")
        if pattern.name in names:
            raise SecretScanError(f"duplicate pattern name: {pattern.name!r}")
        names.add(pattern.name)
    return tuple(patterns)


def _validate_allowlist(allowlist: Iterable[str]) -> frozenset[str]:
    if isinstance(allowlist, (str, bytes)) or not isinstance(allowlist, Iterable):
        raise SecretScanError("allowlist must be an iterable of strings")
    entries = list(allowlist)
    for entry in entries:
        if not isinstance(entry, str) or not entry:
            raise SecretScanError(f"allowlist entries must be non-empty strings: {entry!r}")
    return frozenset(entries)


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
        findings.append(Finding(pattern.name, found.start() + 1))
        pieces.append(line[cursor : found.start()])
        pieces.append(pattern.prefix + REDACTION_MASK)
        cursor = found.end()
    if not findings:
        return None
    pieces.append(line[cursor:])
    return LineReport(line_number, "".join(pieces), tuple(findings))
