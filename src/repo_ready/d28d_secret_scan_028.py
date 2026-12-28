"""Scan text lines for secret-like tokens and report redacted lines (variant d28d-028).

Each line is split into tokens made of ``[A-Za-z0-9_+/-]`` characters. A token
is reported when either:

- it starts with the ``prefix`` of a :class:`PrefixPattern` and is followed by
  at least ``min_body_length`` characters (longer prefixes are tried first, ties
  broken by pattern name, so classification is deterministic); or
- it is at least ``entropy_min_length`` characters long and its Shannon entropy
  reaches ``entropy_threshold`` bits per character (rule :data:`ENTROPY_RULE`).

Tokens listed verbatim in :attr:`ScanConfig.allowlist` (known test fixtures)
are never reported. Reports only carry the line with every finding replaced by
:data:`REDACTION_MASK`, never the raw secret.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

ENTROPY_RULE = "high_entropy"
REDACTION_MASK = "[REDACTED]"

_TOKEN_RE = re.compile(r"[A-Za-z0-9_+/\-]+")
_RULE_NAME_RE = re.compile(r"[a-z][a-z0-9_]*")


class SecretScanError(ValueError):
    """Raised when a pattern, configuration or input line is malformed."""


def _require_int(name: str, value: object, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise SecretScanError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise SecretScanError(f"{name} must be >= {minimum}, got {value}")


@dataclass(frozen=True)
class PrefixPattern:
    """A token rule: a fixed ``prefix`` followed by ``min_body_length`` or more characters."""

    name: str
    prefix: str
    min_body_length: int

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not _RULE_NAME_RE.fullmatch(self.name):
            raise SecretScanError(f"invalid pattern name: {self.name!r}")
        if self.name == ENTROPY_RULE:
            raise SecretScanError(f"pattern name {ENTROPY_RULE!r} is reserved")
        if not isinstance(self.prefix, str) or not _TOKEN_RE.fullmatch(self.prefix):
            raise SecretScanError(f"invalid prefix for pattern {self.name!r}: {self.prefix!r}")
        _require_int("min_body_length", self.min_body_length, 1)


@dataclass(frozen=True)
class ScanConfig:
    """Scanner settings: prefix patterns, entropy rule thresholds and allowlisted fixtures."""

    patterns: tuple[PrefixPattern, ...] = ()
    entropy_threshold: float = 4.0
    entropy_min_length: int = 20
    allowlist: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if not isinstance(self.patterns, tuple) or not all(
            isinstance(pattern, PrefixPattern) for pattern in self.patterns
        ):
            raise SecretScanError("patterns must be a tuple of PrefixPattern")
        names = [pattern.name for pattern in self.patterns]
        if len(set(names)) != len(names):
            raise SecretScanError("pattern names must be unique")
        threshold = self.entropy_threshold
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
            raise SecretScanError("entropy_threshold must be a number")
        if not math.isfinite(threshold) or threshold <= 0:
            raise SecretScanError(f"entropy_threshold must be finite and > 0, got {threshold}")
        _require_int("entropy_min_length", self.entropy_min_length, 1)
        if not isinstance(self.allowlist, frozenset) or not all(
            isinstance(entry, str) and entry for entry in self.allowlist
        ):
            raise SecretScanError("allowlist must be a frozenset of non-empty strings")


@dataclass(frozen=True)
class Finding:
    """A reported token: its rule, 1-based ``line_number`` and ``column``, and ``length``."""

    rule: str
    line_number: int
    column: int
    length: int


@dataclass(frozen=True)
class LineReport:
    """A line with findings, its tokens masked in ``redacted``, findings ordered by column."""

    line_number: int
    redacted: str
    findings: tuple[Finding, ...]


def shannon_entropy(text: str) -> float:
    """Return the Shannon entropy of ``text`` in bits per character (0.0 when empty)."""
    if not isinstance(text, str):
        raise SecretScanError(f"text must be a str, got {type(text).__name__}")
    if not text:
        return 0.0
    total = len(text)
    return -sum(count / total * math.log2(count / total) for count in Counter(text).values())


def _classify(token: str, config: ScanConfig) -> str | None:
    ordered = sorted(config.patterns, key=lambda pattern: (-len(pattern.prefix), pattern.name))
    for pattern in ordered:
        if token.startswith(pattern.prefix) and (
            len(token) - len(pattern.prefix) >= pattern.min_body_length
        ):
            return pattern.name
    if len(token) >= config.entropy_min_length and (
        shannon_entropy(token) >= config.entropy_threshold
    ):
        return ENTROPY_RULE
    return None


def scan_lines(lines: Iterable[str], config: ScanConfig) -> tuple[LineReport, ...]:
    """Scan ``lines`` and return reports for lines with findings, in line order.

    ``lines`` must be an iterable of single-line strings (not a bare ``str``).
    Raises :class:`SecretScanError` for a malformed config or line.
    """
    if not isinstance(config, ScanConfig):
        raise SecretScanError("config must be a ScanConfig")
    if isinstance(lines, (str, bytes)) or not isinstance(lines, Iterable):
        raise SecretScanError("lines must be an iterable of str, not a single string")
    reports: list[LineReport] = []
    for line_number, line in enumerate(lines, start=1):
        if not isinstance(line, str):
            raise SecretScanError(f"line {line_number} must be a str, got {type(line).__name__}")
        if "\n" in line or "\r" in line:
            raise SecretScanError(f"line {line_number} contains a line break")
        findings: list[Finding] = []
        pieces: list[str] = []
        cursor = 0
        for match in _TOKEN_RE.finditer(line):
            token = match.group()
            if token in config.allowlist:
                continue
            rule = _classify(token, config)
            if rule is None:
                continue
            findings.append(Finding(rule, line_number, match.start() + 1, len(token)))
            pieces.append(line[cursor : match.start()])
            pieces.append(REDACTION_MASK)
            cursor = match.end()
        if findings:
            pieces.append(line[cursor:])
            reports.append(LineReport(line_number, "".join(pieces), tuple(findings)))
    return tuple(reports)
