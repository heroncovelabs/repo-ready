"""Scan text lines for secret-looking tokens (variant d28d-088).

A *token* is a maximal run of ``[A-Za-z0-9_+/-]`` characters on one line. A
:class:`TokenPattern` matches a token when all of its configured conditions
hold:

- ``prefix`` (optional): the token starts with this string;
- ``min_length``: the token has at least this many characters;
- ``min_entropy`` (optional): the Shannon entropy of the token, in bits per
  character, is at least this value.

At least one of ``prefix`` and a positive ``min_entropy`` must be set, so a
pattern can never match every long word. Each token is reported at most once,
under the first matching pattern in the order given.

:func:`scan_lines` returns :class:`SecretFinding` records whose
``redacted_line`` has every matched token replaced by :data:`REDACTED`; raw
token values never appear in a finding. Tokens listed in ``allowlist`` (for
example known test fixtures) are skipped. Results are sorted by
``(line_number, column, rule)``.

Invalid arguments raise ``TypeError`` when the type is wrong and ``ValueError``
when the value is out of range or malformed. Only the standard library is used.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Collection, Sequence
from dataclasses import dataclass

__all__ = [
    "DEFAULT_PATTERNS",
    "REDACTED",
    "SecretFinding",
    "TokenPattern",
    "redact_line",
    "scan_lines",
    "shannon_entropy",
]

REDACTED = "[REDACTED]"

_TOKEN_CHARS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_+/-")
_TOKEN_RE = re.compile(r"[A-Za-z0-9_+/-]+")
_MAX_ENTROPY = 8.0  # bits per character for a byte alphabet

@dataclass(frozen=True)
class TokenPattern:
    """A named rule that recognises secret-looking tokens."""

    name: str
    prefix: str = ""
    min_length: int = 16
    min_entropy: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise TypeError(f"name must be str, not {type(self.name).__name__}")
        if not self.name.strip():
            raise ValueError("name must not be empty")
        if not isinstance(self.prefix, str):
            raise TypeError(f"prefix must be str, not {type(self.prefix).__name__}")
        if any(ch not in _TOKEN_CHARS for ch in self.prefix):
            raise ValueError("prefix may only contain token characters [A-Za-z0-9_+/-]")
        if isinstance(self.min_length, bool) or not isinstance(self.min_length, int):
            raise TypeError(f"min_length must be int, not {type(self.min_length).__name__}")
        if self.min_length < 1:
            raise ValueError("min_length must be at least 1")
        if isinstance(self.min_entropy, bool) or not isinstance(self.min_entropy, (int, float)):
            raise TypeError(f"min_entropy must be a number, not {type(self.min_entropy).__name__}")
        # Range check before any float conversion, so huge ints cannot overflow.
        if not 0 <= self.min_entropy <= _MAX_ENTROPY:  # False for NaN as well
            raise ValueError(f"min_entropy must be between 0 and {_MAX_ENTROPY:g}")
        if not self.prefix and self.min_entropy <= 0:
            raise ValueError("pattern needs a prefix or a positive min_entropy")
        object.__setattr__(self, "min_entropy", float(self.min_entropy))

    def matches(self, token: str) -> bool:
        """Return True when ``token`` satisfies this pattern."""
        if not isinstance(token, str):
            raise TypeError(f"token must be str, not {type(token).__name__}")
        if self.prefix and not token.startswith(self.prefix):
            return False
        if len(token) < self.min_length:
            return False
        return shannon_entropy(token) >= self.min_entropy


@dataclass(frozen=True)
class SecretFinding:
    """One matched token. ``redacted_line`` never contains the raw token."""

    line_number: int
    column: int
    rule: str
    length: int
    redacted_line: str


# Prefix patterns for well-known token formats, plus one generic entropy rule.
DEFAULT_PATTERNS: tuple[TokenPattern, ...] = (
    TokenPattern("aws-access-key-id", prefix="AKIA", min_length=20),
    TokenPattern("github-token-ghp", prefix="ghp_", min_length=36),
    TokenPattern("github-token-gho", prefix="gho_", min_length=36),
    TokenPattern("github-token-ghu", prefix="ghu_", min_length=36),
    TokenPattern("github-token-ghs", prefix="ghs_", min_length=36),
    TokenPattern("github-token-ghr", prefix="ghr_", min_length=36),
    TokenPattern("slack-token-xoxb", prefix="xoxb-", min_length=15),
    TokenPattern("slack-token-xoxp", prefix="xoxp-", min_length=15),
    TokenPattern("api-key-sk", prefix="sk-", min_length=20),
    TokenPattern("high-entropy", min_length=32, min_entropy=4.0),
)


def shannon_entropy(token: str) -> float:
    """Return the Shannon entropy of ``token`` in bits per character (0.0 when empty)."""
    if not isinstance(token, str):
        raise TypeError(f"token must be str, not {type(token).__name__}")
    if not token:
        return 0.0
    total = len(token)
    return -sum((count / total) * math.log2(count / total) for count in Counter(token).values())


def _validate_lines(lines: object) -> Sequence[str]:
    if isinstance(lines, (str, bytes, bytearray)) or not isinstance(lines, Sequence):
        raise TypeError(f"lines must be a list or tuple of str, not {type(lines).__name__}")
    for index, line in enumerate(lines, start=1):
        if not isinstance(line, str):
            raise TypeError(f"line {index} must be str, not {type(line).__name__}")
        if "\n" in line or "\r" in line:
            raise ValueError(f"line {index} must not contain line breaks")
    return lines


def _validate_patterns(patterns: object) -> tuple[TokenPattern, ...]:
    if isinstance(patterns, (str, bytes, bytearray)) or not isinstance(patterns, Sequence):
        raise TypeError(f"patterns must be a list or tuple, not {type(patterns).__name__}")
    for pattern in patterns:
        if not isinstance(pattern, TokenPattern):
            raise TypeError(f"patterns must hold TokenPattern, not {type(pattern).__name__}")
    names = [pattern.name for pattern in patterns]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ValueError(f"duplicate pattern names: {', '.join(duplicates)}")
    return tuple(patterns)


def _validate_allowlist(allowlist: object) -> frozenset[str]:
    if isinstance(allowlist, (str, bytes, bytearray)) or not isinstance(allowlist, Collection):
        raise TypeError(f"allowlist must be a collection of str, not {type(allowlist).__name__}")
    for entry in allowlist:
        if not isinstance(entry, str):
            raise TypeError(f"allowlist entries must be str, not {type(entry).__name__}")
        if not entry:
            raise ValueError("allowlist entries must not be empty")
    return frozenset(allowlist)


def _classify(token: str, patterns: tuple[TokenPattern, ...]) -> str | None:
    for pattern in patterns:
        if pattern.matches(token):
            return pattern.name
    return None


def scan_lines(
    lines: Sequence[str],
    patterns: Sequence[TokenPattern] | None = None,
    allowlist: Collection[str] | None = None,
) -> tuple[SecretFinding, ...]:
    """Return a finding for every secret-looking token in ``lines``.

    ``lines`` is a list or tuple of strings without line breaks; line numbers
    are 1-based. ``patterns`` defaults to :data:`DEFAULT_PATTERNS`; ``None``
    means "not given". ``allowlist`` holds exact token values to skip; ``None``
    means no allowlist.
    """
    checked_lines = _validate_lines(lines)
    rules = DEFAULT_PATTERNS if patterns is None else _validate_patterns(patterns)
    allowed = frozenset() if allowlist is None else _validate_allowlist(allowlist)

    findings: list[SecretFinding] = []
    for line_number, line in enumerate(checked_lines, start=1):
        hits: list[tuple[re.Match[str], str]] = []
        for match in _TOKEN_RE.finditer(line):
            token = match.group()
            if token in allowed:
                continue
            rule = _classify(token, rules)
            if rule is not None:
                hits.append((match, rule))
        if not hits:
            continue
        redacted = redact_line(line, [match.span() for match, _ in hits])
        for match, rule in hits:
            findings.append(
                SecretFinding(
                    line_number=line_number,
                    column=match.start() + 1,
                    rule=rule,
                    length=len(match.group()),
                    redacted_line=redacted,
                )
            )
    return tuple(findings)


def redact_line(line: str, spans: Sequence[tuple[int, int]] = ()) -> str:
    """Return ``line`` with each ``(start, end)`` span replaced by :data:`REDACTED`.

    Spans must lie within the line and must not overlap. With no spans the
    line is returned unchanged.
    """
    if not isinstance(line, str):
        raise TypeError(f"line must be str, not {type(line).__name__}")
    if isinstance(spans, (str, bytes, bytearray)) or not isinstance(spans, Sequence):
        raise TypeError(f"spans must be a list or tuple, not {type(spans).__name__}")
    ordered: list[tuple[int, int]] = []
    for span in spans:
        if not isinstance(span, tuple) or len(span) != 2:
            raise TypeError("each span must be a (start, end) tuple")
        start, end = span
        if isinstance(start, bool) or isinstance(end, bool) or not isinstance(start, int) or not isinstance(end, int):
            raise TypeError("span bounds must be int")
        if not 0 <= start < end <= len(line):
            raise ValueError(f"span {span} is outside the line")
        ordered.append((start, end))
    ordered.sort()
    for (_, previous_end), (next_start, _) in zip(ordered, ordered[1:]):
        if next_start < previous_end:
            raise ValueError("spans must not overlap")
    pieces: list[str] = []
    cursor = 0
    for start, end in ordered:
        pieces.append(line[cursor:start])
        pieces.append(REDACTED)
        cursor = end
    pieces.append(line[cursor:])
    return "".join(pieces)
