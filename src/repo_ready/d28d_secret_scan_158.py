"""Line-oriented secret scanner driven by prefix/entropy token patterns.

``scan_lines`` splits every line into candidate tokens (runs of
``[A-Za-z0-9_\\-+/=.]``) and checks each token against the supplied
:class:`TokenPattern` rules. A token matches a pattern when it starts with the
pattern's prefix, the remaining body is at least ``min_body_length``
characters long and the body's Shannon entropy reaches ``min_entropy`` bits
per character. Tokens listed in the allowlist (known test fixtures) are never
reported.

Results are :class:`LineReport` values ordered by line number. Reports never
carry a raw secret: each matched token is replaced in ``redacted_line`` by its
prefix followed by :data:`REDACTION_MASK`.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

REDACTION_MASK = "****"

_TOKEN_RE = re.compile(r"[A-Za-z0-9_\-+/=.]+")
_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")


class SecretScanError(ValueError):
    """Raised when scan inputs are malformed."""


@dataclass(frozen=True)
class TokenPattern:
    """A rule matching tokens by literal prefix, body length and body entropy."""

    name: str
    prefix: str
    min_body_length: int
    min_entropy: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not _NAME_RE.match(self.name):
            raise SecretScanError(f"invalid pattern name: {self.name!r}")
        if not isinstance(self.prefix, str) or not self.prefix:
            raise SecretScanError(f"pattern {self.name}: prefix must be a non-empty string")
        if _TOKEN_RE.fullmatch(self.prefix) is None:
            raise SecretScanError(f"pattern {self.name}: prefix contains non-token characters")
        if (
            isinstance(self.min_body_length, bool)
            or not isinstance(self.min_body_length, int)
            or self.min_body_length < 1
        ):
            raise SecretScanError(f"pattern {self.name}: min_body_length must be an int >= 1")
        if (
            isinstance(self.min_entropy, bool)
            or not isinstance(self.min_entropy, (int, float))
            or not math.isfinite(self.min_entropy)
            or self.min_entropy < 0
        ):
            raise SecretScanError(f"pattern {self.name}: min_entropy must be a finite number >= 0")


@dataclass(frozen=True)
class Finding:
    """A matched token: 1-based ``column`` and the name of the matching pattern."""

    column: int
    pattern: str


@dataclass(frozen=True)
class LineReport:
    """All findings on one line (1-based ``line_number``) plus the redacted line."""

    line_number: int
    findings: tuple[Finding, ...]
    redacted_line: str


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
) -> tuple[LineReport, ...]:
    """Return reports for lines containing non-allowlisted secret tokens.

    When several patterns match one token, the one with the longest prefix wins,
    ties broken by pattern name. Lines without findings are omitted.
    Raises :class:`SecretScanError` for malformed lines, patterns or allowlist.
    """
    checked_lines = _validate_lines(lines)
    ordered = _validate_patterns(patterns)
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
            pattern = _match_token(token, ordered)
            if pattern is None:
                continue
            findings.append(Finding(found.start() + 1, pattern.name))
            pieces.append(line[cursor : found.start()])
            pieces.append(pattern.prefix + REDACTION_MASK)
            cursor = found.end()
        if findings:
            pieces.append(line[cursor:])
            reports.append(LineReport(line_number, tuple(findings), "".join(pieces)))
    return tuple(reports)


def _match_token(token: str, patterns: Sequence[TokenPattern]) -> TokenPattern | None:
    for pattern in patterns:
        if not token.startswith(pattern.prefix):
            continue
        body = token[len(pattern.prefix) :]
        if len(body) >= pattern.min_body_length and shannon_entropy(body) >= pattern.min_entropy:
            return pattern
    return None


def _validate_lines(lines: Sequence[str]) -> tuple[str, ...]:
    if isinstance(lines, (str, bytes)) or not isinstance(lines, Sequence):
        raise SecretScanError("lines must be a sequence of strings")
    for index, line in enumerate(lines, start=1):
        if not isinstance(line, str):
            raise SecretScanError(f"line {index} is not a string")
        if "\n" in line or "\r" in line:
            raise SecretScanError(f"line {index} contains a line break")
    return tuple(lines)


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
            raise SecretScanError(f"duplicate pattern name: {pattern.name}")
        names.add(pattern.name)
    return tuple(sorted(patterns, key=lambda p: (-len(p.prefix), p.name)))


def _validate_allowlist(allowlist: Iterable[str]) -> frozenset[str]:
    if isinstance(allowlist, (str, bytes)):
        raise SecretScanError("allowlist must be an iterable of strings, not a string")
    entries = tuple(allowlist)
    for entry in entries:
        if not isinstance(entry, str) or not entry:
            raise SecretScanError(f"invalid allowlist entry: {entry!r}")
    return frozenset(entries)
