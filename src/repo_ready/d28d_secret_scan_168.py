"""Scan text lines for secret-like tokens (variant d28d-168).

``scan_lines(lines)`` checks each line against a set of :class:`TokenPattern`
rules and returns :class:`SecretFinding` records, sorted by line number and
column. Two rule kinds are supported:

- prefix rules: a token that starts with a fixed prefix (for example ``ghp_``)
  followed by at least ``min_length - len(prefix)`` token characters. When
  ``min_entropy`` is above zero the part after the prefix must also reach that
  Shannon entropy (bits per character);
- entropy rules (empty prefix): a run of token characters of at least
  ``min_length`` characters whose entropy reaches ``min_entropy``.

Tokens whose exact text is listed in ``allowlist`` (for example test fixtures)
are not reported. Every reported line is returned with its reported tokens
replaced by :data:`REDACTED`, so raw secret values never appear in a report.

Invalid arguments raise ``TypeError`` (wrong type) or ``ValueError`` (right
type, wrong value). Only the Python standard library is used and results are
fully deterministic.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache

__all__ = [
    "DEFAULT_PATTERNS",
    "REDACTED",
    "SecretFinding",
    "TokenPattern",
    "scan_lines",
]

REDACTED = "[REDACTED]"

MAX_TOKEN_LENGTH = 4096
MAX_ENTROPY = 8.0  # bits per character for byte-valued text

_TOKEN_CHARS = r"A-Za-z0-9_\-"
_ENTROPY_RUN = re.compile(r"[A-Za-z0-9_+/=\-]+")
_PREFIX_CHARS = re.compile(r"[A-Za-z0-9_+/=\-]*")


@dataclass(frozen=True)
class TokenPattern:
    """A rule describing one kind of secret-like token.

    ``prefix`` is empty for entropy rules. ``min_length`` is the minimum length
    of the whole token, prefix included. ``min_entropy`` is in bits per
    character, between 0 and 8; entropy rules require a value above zero.
    """

    name: str
    prefix: str = ""
    min_length: int = 16
    min_entropy: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise TypeError("name must be a str")
        if not self.name.strip():
            raise ValueError("name must not be empty")
        if not isinstance(self.prefix, str):
            raise TypeError("prefix must be a str")
        if any(ch.isspace() for ch in self.prefix):
            raise ValueError("prefix must not contain whitespace")
        if not _PREFIX_CHARS.fullmatch(self.prefix):
            raise ValueError("prefix may only contain token characters")
        if isinstance(self.min_length, bool) or not isinstance(self.min_length, int):
            raise TypeError("min_length must be an int")
        if not 1 <= self.min_length <= MAX_TOKEN_LENGTH:
            raise ValueError(f"min_length must be between 1 and {MAX_TOKEN_LENGTH}")
        if isinstance(self.min_entropy, bool) or not isinstance(self.min_entropy, (int, float)):
            raise TypeError("min_entropy must be a real number")
        if isinstance(self.min_entropy, float) and not math.isfinite(self.min_entropy):
            raise ValueError("min_entropy must be finite")
        if not 0 <= self.min_entropy <= MAX_ENTROPY:
            raise ValueError(f"min_entropy must be between 0 and {MAX_ENTROPY:g}")
        if not self.prefix and self.min_entropy <= 0:
            raise ValueError("entropy rules (empty prefix) need min_entropy above 0")
        object.__setattr__(self, "min_entropy", float(self.min_entropy))


@dataclass(frozen=True)
class SecretFinding:
    """One reported token. ``line_number`` and ``column`` are 1-based.

    ``start`` and ``end`` are 0-based offsets of the token in its line.
    ``redacted_line`` is the line with every reported token replaced by
    :data:`REDACTED`.
    """

    line_number: int
    column: int
    start: int
    end: int
    rule: str
    redacted_line: str


DEFAULT_PATTERNS: tuple[TokenPattern, ...] = (
    TokenPattern("aws-access-key-id", prefix="AKIA", min_length=20),
    TokenPattern("github-token", prefix="ghp_", min_length=40),
    TokenPattern("slack-token", prefix="xoxb-", min_length=15),
    TokenPattern("api-key-sk", prefix="sk-", min_length=24, min_entropy=3.0),
    TokenPattern("high-entropy-string", min_length=20, min_entropy=4.5),
)


@lru_cache(maxsize=None)
def _compile(pattern: TokenPattern) -> re.Pattern[str]:
    if not pattern.prefix:
        return _ENTROPY_RUN
    body_min = max(1, pattern.min_length - len(pattern.prefix))
    return re.compile(
        rf"(?<![{_TOKEN_CHARS}])" + re.escape(pattern.prefix) + rf"[{_TOKEN_CHARS}]{{{body_min},}}(?![{_TOKEN_CHARS}])"
    )


def _shannon_entropy(text: str) -> float:
    total = len(text)
    return -sum((n / total) * math.log2(n / total) for n in Counter(text).values())


def _validate_patterns(patterns: object) -> tuple[TokenPattern, ...]:
    if isinstance(patterns, (str, bytes)) or not isinstance(patterns, Sequence):
        raise TypeError("patterns must be a sequence of TokenPattern")
    if not patterns:
        raise ValueError("at least one pattern is required")
    for pattern in patterns:
        if not isinstance(pattern, TokenPattern):
            raise TypeError("patterns must contain only TokenPattern instances")
    names = [pattern.name for pattern in patterns]
    if len(set(names)) != len(names):
        raise ValueError("pattern names must be unique")
    return tuple(patterns)


def _validate_allowlist(allowlist: object) -> frozenset[str]:
    if allowlist is None:
        return frozenset()
    if isinstance(allowlist, (str, bytes)) or not isinstance(allowlist, Iterable):
        raise TypeError("allowlist must be an iterable of str or None")
    items: set[str] = set()
    for item in allowlist:
        if not isinstance(item, str):
            raise TypeError("allowlist entries must be str")
        if not item:
            raise ValueError("allowlist entries must not be empty")
        items.add(item)
    return frozenset(items)


def _validate_lines(lines: object) -> tuple[str, ...]:
    if isinstance(lines, (str, bytes)) or not isinstance(lines, Sequence):
        raise TypeError("lines must be a sequence of str")
    checked: list[str] = []
    for index, line in enumerate(lines, start=1):
        if not isinstance(line, str):
            raise TypeError(f"line {index} must be a str")
        if "\n" in line or "\r" in line:
            raise ValueError(f"line {index} must not contain line breaks")
        checked.append(line)
    return tuple(checked)


def _candidates(line: str, patterns: tuple[TokenPattern, ...]) -> list[tuple[int, int, int, str, str]]:
    """Return (start, end, pattern_index, token) for every rule match in ``line``."""
    found: list[tuple[int, int, int, str, str]] = []
    for index, pattern in enumerate(patterns):
        for match in _compile(pattern).finditer(line):
            token = match.group(0)
            if pattern.prefix:
                body = token[len(pattern.prefix) :]
                if pattern.min_entropy and _shannon_entropy(body) < pattern.min_entropy:
                    continue
            else:
                if len(token) < pattern.min_length or _shannon_entropy(token) < pattern.min_entropy:
                    continue
            found.append((match.start(), match.end(), index, token, pattern.name))
    return found


def scan_lines(
    lines: Sequence[str],
    *,
    patterns: Sequence[TokenPattern] = DEFAULT_PATTERNS,
    allowlist: Iterable[str] | None = None,
) -> list[SecretFinding]:
    """Scan ``lines`` and return findings sorted by (line, column, rule).

    ``lines`` is a sequence of single-line strings; an empty sequence gives an
    empty result. ``allowlist`` holds exact token texts to ignore, and ``None``
    means no allowlist. Overlapping matches are reported once: the longer match
    wins, and ties go to the earlier pattern in ``patterns``.
    """
    checked_lines = _validate_lines(lines)
    rules = _validate_patterns(patterns)
    allowed = _validate_allowlist(allowlist)

    findings: list[SecretFinding] = []
    for line_number, line in enumerate(checked_lines, start=1):
        candidates = sorted(_candidates(line, rules), key=lambda c: (c[0], -(c[1] - c[0]), c[2]))
        accepted: list[tuple[int, int, str, str]] = []
        last_end = 0
        for start, end, _index, token, name in candidates:
            if start < last_end:
                continue
            last_end = end
            if token in allowed:
                continue
            accepted.append((start, end, name, token))
        if not accepted:
            continue
        redacted = line
        for start, end, _name, _token in reversed(accepted):
            redacted = redacted[:start] + REDACTED + redacted[end:]
        for start, end, name, _token in accepted:
            findings.append(
                SecretFinding(
                    line_number=line_number,
                    column=start + 1,
                    start=start,
                    end=end,
                    rule=name,
                    redacted_line=redacted,
                )
            )
    return findings
