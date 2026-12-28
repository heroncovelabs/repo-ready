"""Line-oriented secret scanner driven by prefix/entropy token patterns (variant d28d-098).

Each line is split into tokens (maximal runs of :data:`TOKEN_CHARS`). A token
matches a :class:`TokenPattern` when it starts with the pattern's prefix, is at
least ``min_length`` characters long, and the part after the prefix has a
Shannon entropy of at least ``min_entropy`` bits per character. Tokens listed
in the allowlist (known test fixtures) are never reported.

Reports never carry the raw secret: every matched token is replaced in the
line by its prefix followed by :data:`REDACTION_MASK`.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

TOKEN_CHARS = r"A-Za-z0-9_\-+/"
REDACTION_MASK = "****"

_TOKEN_RE = re.compile(f"[{TOKEN_CHARS}]+")


class SecretScanError(ValueError):
    """Raised when scan inputs or pattern definitions are malformed."""


@dataclass(frozen=True)
class TokenPattern:
    """A credential shape: a literal prefix plus length and entropy thresholds."""

    name: str
    prefix: str
    min_length: int
    min_entropy: float

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise SecretScanError("pattern name must be a non-empty string")
        if not isinstance(self.prefix, str) or not _TOKEN_RE.fullmatch(self.prefix):
            raise SecretScanError(f"pattern {self.name!r}: prefix must be non-empty token characters")
        if not _is_int(self.min_length) or self.min_length <= len(self.prefix):
            raise SecretScanError(
                f"pattern {self.name!r}: min_length must be an int greater than the prefix length"
            )
        if (
            isinstance(self.min_entropy, bool)
            or not isinstance(self.min_entropy, (int, float))
            or not math.isfinite(self.min_entropy)
            or self.min_entropy < 0
        ):
            raise SecretScanError(f"pattern {self.name!r}: min_entropy must be a finite number >= 0")

    def matches(self, token: str) -> bool:
        """Return whether ``token`` has this pattern's prefix, length and entropy."""
        return (
            token.startswith(self.prefix)
            and len(token) >= self.min_length
            and shannon_entropy(token[len(self.prefix) :]) >= self.min_entropy
        )


@dataclass(frozen=True)
class Finding:
    """A matched token; ``column`` is 1-based and the token itself is not kept."""

    pattern: str
    column: int


@dataclass(frozen=True)
class LineReport:
    """All findings on one line (1-based ``line_number``) and the redacted line."""

    line_number: int
    redacted_line: str
    findings: tuple[Finding, ...]


def shannon_entropy(value: str) -> float:
    """Return the Shannon entropy of ``value`` in bits per character (0.0 if empty)."""
    if not value:
        return 0.0
    total = len(value)
    return -sum(n / total * math.log2(n / total) for n in Counter(value).values())


def scan_lines(
    lines: Sequence[str],
    patterns: Sequence[TokenPattern],
    allowlist: Iterable[str] = (),
) -> tuple[LineReport, ...]:
    """Scan ``lines`` and return one report per line with findings, in line order.

    When several patterns match a token the first one in ``patterns`` wins, so
    results depend only on the inputs. Raises :class:`SecretScanError` for a
    non-sequence or string ``lines``, non-string or multi-line entries, invalid
    or duplicate-named patterns, and non-string or empty allowlist entries.
    """
    checked_lines = _validate_lines(lines)
    checked_patterns = _validate_patterns(patterns)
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
            pattern = next((p for p in checked_patterns if p.matches(token)), None)
            if pattern is None:
                continue
            findings.append(Finding(pattern.name, found.start() + 1))
            pieces.append(line[cursor : found.start()])
            pieces.append(pattern.prefix + REDACTION_MASK)
            cursor = found.end()
        if findings:
            pieces.append(line[cursor:])
            reports.append(LineReport(line_number, "".join(pieces), tuple(findings)))
    return tuple(reports)


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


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
    seen: set[str] = set()
    for pattern in patterns:
        if not isinstance(pattern, TokenPattern):
            raise SecretScanError("patterns must contain only TokenPattern instances")
        if pattern.name in seen:
            raise SecretScanError(f"duplicate pattern name {pattern.name!r}")
        seen.add(pattern.name)
    return tuple(patterns)


def _validate_allowlist(allowlist: Iterable[str]) -> frozenset[str]:
    if isinstance(allowlist, (str, bytes)) or not isinstance(allowlist, Iterable):
        raise SecretScanError("allowlist must be an iterable of strings")
    entries = tuple(allowlist)
    if any(not isinstance(entry, str) or not entry for entry in entries):
        raise SecretScanError("allowlist entries must be non-empty strings")
    return frozenset(entries)
