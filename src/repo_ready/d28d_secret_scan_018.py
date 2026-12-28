"""Line-oriented secret scanner with prefix/entropy rules and redacted reports.

``scan_lines`` splits every input line into tokens (runs of
``[A-Za-z0-9_+/-]`` with optional trailing ``=`` padding) and checks each
token against the given rules, in order:

- :class:`PrefixRule` matches a token that starts with a literal prefix and
  has at least ``min_body_length`` characters after it;
- :class:`EntropyRule` matches a token of at least ``min_length`` characters
  whose Shannon entropy reaches ``min_entropy`` bits per character.

The first matching rule wins, so each token yields at most one finding.
Tokens listed in the allowlist (known test fixtures) are never reported, only
counted. Reports never carry raw secrets: each flagged token is replaced in
the line text by ``[REDACTED:<rule>]``.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Union

TOKEN_RE = re.compile(r"[A-Za-z0-9_+/-]+=*")
RULE_NAME_RE = re.compile(r"[a-z][a-z0-9_]*")
MAX_ENTROPY = 8.0


class SecretScanError(ValueError):
    """Raised when scanner rules, lines or allowlist entries are invalid."""


def _require_positive_int(value: object, field: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise SecretScanError(f"{field} must be a positive integer")


def _require_rule_name(name: object) -> None:
    if not isinstance(name, str) or not RULE_NAME_RE.fullmatch(name):
        raise SecretScanError("rule name must match [a-z][a-z0-9_]*")


@dataclass(frozen=True)
class PrefixRule:
    """Flag tokens starting with ``prefix`` followed by ``min_body_length``+ characters."""

    name: str
    prefix: str
    min_body_length: int

    def __post_init__(self) -> None:
        _require_rule_name(self.name)
        if not isinstance(self.prefix, str) or not TOKEN_RE.fullmatch(self.prefix):
            raise SecretScanError(f"rule {self.name}: prefix must be non-empty token characters")
        _require_positive_int(self.min_body_length, f"rule {self.name}: min_body_length")

    def matches(self, token: str) -> bool:
        return token.startswith(self.prefix) and len(token) - len(self.prefix) >= self.min_body_length


@dataclass(frozen=True)
class EntropyRule:
    """Flag tokens of ``min_length``+ characters with entropy >= ``min_entropy``."""

    name: str
    min_length: int
    min_entropy: float

    def __post_init__(self) -> None:
        _require_rule_name(self.name)
        _require_positive_int(self.min_length, f"rule {self.name}: min_length")
        entropy = self.min_entropy
        if (
            isinstance(entropy, bool)
            or not isinstance(entropy, (int, float))
            or not 0 < entropy <= MAX_ENTROPY
        ):
            raise SecretScanError(
                f"rule {self.name}: min_entropy must be a number in (0, {MAX_ENTROPY}]"
            )

    def matches(self, token: str) -> bool:
        return len(token) >= self.min_length and shannon_entropy(token) >= self.min_entropy


Rule = Union[PrefixRule, EntropyRule]

DEFAULT_RULES: tuple[Rule, ...] = (
    PrefixRule("aws_access_key", "AKIA", 16),
    PrefixRule("github_pat", "ghp_", 36),
    PrefixRule("slack_token", "xoxb-", 20),
    EntropyRule("high_entropy", 24, 4.0),
)


@dataclass(frozen=True)
class Finding:
    """A flagged token: 1-based ``line_number``/``column``, its rule and length."""

    line_number: int
    column: int
    rule: str
    length: int


@dataclass(frozen=True)
class LineReport:
    """A line with at least one finding; ``text`` has every flagged token redacted."""

    line_number: int
    text: str
    findings: tuple[Finding, ...]


@dataclass(frozen=True)
class ScanReport:
    """Reports for flagged lines in line order, plus the count of allowlisted tokens."""

    lines: tuple[LineReport, ...]
    allowlisted: int

    @property
    def findings(self) -> tuple[Finding, ...]:
        return tuple(finding for line in self.lines for finding in line.findings)

    @property
    def clean(self) -> bool:
        return not self.lines


def shannon_entropy(value: str) -> float:
    """Return the Shannon entropy of ``value`` in bits per character."""
    if not value:
        return 0.0
    total = len(value)
    return -sum(n / total * math.log2(n / total) for n in Counter(value).values())


def redaction_marker(rule: str) -> str:
    """Return the text that replaces a token flagged by ``rule``."""
    return f"[REDACTED:{rule}]"


def scan_lines(
    lines: Sequence[str],
    rules: Sequence[Rule] = DEFAULT_RULES,
    allowlist: Iterable[str] = (),
) -> ScanReport:
    """Scan ``lines`` (one record each, without line breaks) and return a :class:`ScanReport`.

    Raises :class:`SecretScanError` for a non-sequence or malformed line, an
    empty or duplicate-named rule set, or an invalid allowlist entry.
    """
    checked_lines = _validate_lines(lines)
    checked_rules = _validate_rules(rules)
    allowed = _validate_allowlist(allowlist)

    reports: list[LineReport] = []
    allowlisted = 0
    for line_number, line in enumerate(checked_lines, start=1):
        findings: list[Finding] = []
        pieces: list[str] = []
        cursor = 0
        for found in TOKEN_RE.finditer(line):
            token = found.group()
            rule = next((r for r in checked_rules if r.matches(token)), None)
            if rule is None:
                continue
            if token in allowed:
                allowlisted += 1
                continue
            findings.append(Finding(line_number, found.start() + 1, rule.name, len(token)))
            pieces.append(line[cursor : found.start()])
            pieces.append(redaction_marker(rule.name))
            cursor = found.end()
        if findings:
            pieces.append(line[cursor:])
            reports.append(LineReport(line_number, "".join(pieces), tuple(findings)))
    return ScanReport(tuple(reports), allowlisted)


def _validate_lines(lines: object) -> tuple[str, ...]:
    if isinstance(lines, (str, bytes)) or not isinstance(lines, Sequence):
        raise SecretScanError("lines must be a sequence of strings")
    for index, line in enumerate(lines):
        if not isinstance(line, str):
            raise SecretScanError(f"line {index + 1} is not a string")
        if "\n" in line or "\r" in line:
            raise SecretScanError(f"line {index + 1} contains a line break")
    return tuple(lines)


def _validate_rules(rules: object) -> tuple[Rule, ...]:
    if isinstance(rules, (str, bytes)) or not isinstance(rules, Sequence):
        raise SecretScanError("rules must be a sequence of PrefixRule or EntropyRule")
    if not rules:
        raise SecretScanError("at least one rule is required")
    names: set[str] = set()
    for rule in rules:
        if not isinstance(rule, (PrefixRule, EntropyRule)):
            raise SecretScanError("rules must be a sequence of PrefixRule or EntropyRule")
        if rule.name in names:
            raise SecretScanError(f"duplicate rule name: {rule.name}")
        names.add(rule.name)
    return tuple(rules)


def _validate_allowlist(allowlist: object) -> frozenset[str]:
    if isinstance(allowlist, (str, bytes)) or not isinstance(allowlist, Iterable):
        raise SecretScanError("allowlist must be an iterable of strings")
    entries = tuple(allowlist)
    for entry in entries:
        if not isinstance(entry, str) or not TOKEN_RE.fullmatch(entry):
            raise SecretScanError("allowlist entries must be non-empty token strings")
    return frozenset(entries)
