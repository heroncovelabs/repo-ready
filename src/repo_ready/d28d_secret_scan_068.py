"""Scan text lines for credential-shaped tokens (variant d28d-068).

Two kinds of rules are supported and combined by :func:`scan_lines`:

- :class:`PrefixRule`: a fixed prefix (for example ``AKIA`` or ``xoxb-``)
  followed by a body of allowed characters within a length range;
- :class:`EntropyRule`: a run of token characters of at least ``min_length``
  characters that mixes letters and digits and whose Shannon entropy reaches
  ``min_entropy`` bits per character. Spans already claimed by a prefix rule on
  the same line are not reported twice.

Tokens listed in an allowlist (known test fixtures) are never reported. Every
finding carries the line with each reported token replaced by
:data:`REDACTED`, so raw secret values never appear in a report.

Results are sorted by ``(path, line_no, column, rule)``. Invalid arguments
raise :class:`TypeError` or :class:`ValueError`. Only the Python standard
library is used.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

__all__ = [
    "DEFAULT_ENTROPY_RULE",
    "DEFAULT_PATTERNS",
    "DEFAULT_PREFIX_RULES",
    "REDACTED",
    "EntropyRule",
    "Finding",
    "LineRecord",
    "PrefixRule",
    "scan_lines",
    "scan_text",
]

REDACTED = "[REDACTED]"

_TOKEN_CHARS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-")
_UPPER_DIGITS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
_ENTROPY_CHARS = frozenset(_TOKEN_CHARS | {"+", "/"})
_MAX_ENTROPY = 8.0  # upper bound for Shannon entropy of a byte-like alphabet
MAX_TOKEN_LENGTH = 4096  # longest token length a rule may be configured with


def _check_name(name: object, label: str) -> str:
    if type(name) is not str:
        raise TypeError(f"{label} must be a str, not {type(name).__name__}")
    if not name or name != name.strip():
        raise ValueError(f"{label} must be non-empty and free of surrounding whitespace")
    return name


def _check_int(value: object, label: str, minimum: int, maximum: int | None = None) -> int:
    if type(value) is not int:
        raise TypeError(f"{label} must be an int, not {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{label} must be >= {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise ValueError(f"{label} must be <= {maximum}, got {value}")
    return value


def _check_charset(chars: object, label: str) -> frozenset[str]:
    if not isinstance(chars, (set, frozenset)):
        raise TypeError(f"{label} must be a set or frozenset of characters")
    for ch in chars:
        if type(ch) is not str or len(ch) != 1:
            raise TypeError(f"{label} must contain only single characters")
    if not chars:
        raise ValueError(f"{label} must not be empty")
    return frozenset(chars)


def _char_class(chars: frozenset[str]) -> str:
    return "[" + "".join(re.escape(ch) for ch in sorted(chars)) + "]"


@dataclass(frozen=True)
class PrefixRule:
    """Match ``prefix`` followed by ``min_body_length``..``max_body_length`` body characters.

    ``max_body_length`` of ``None`` means unbounded. The body must end at a
    character that is not in ``body_chars``, and the prefix must not follow a
    token character, so a longer token is never reported as a shorter one.
    """

    name: str
    prefix: str
    min_body_length: int
    max_body_length: int | None = None
    body_chars: frozenset[str] = _TOKEN_CHARS
    _regex: re.Pattern[str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        _check_name(self.name, "PrefixRule.name")
        if type(self.prefix) is not str or not self.prefix:
            raise ValueError("PrefixRule.prefix must be a non-empty str")
        _check_int(self.min_body_length, "PrefixRule.min_body_length", 1, MAX_TOKEN_LENGTH)
        if self.max_body_length is not None:
            _check_int(self.max_body_length, "PrefixRule.max_body_length", 1, MAX_TOKEN_LENGTH)
            if self.max_body_length < self.min_body_length:
                raise ValueError("PrefixRule.max_body_length must be >= min_body_length")
        body = _check_charset(self.body_chars, "PrefixRule.body_chars")
        object.__setattr__(self, "body_chars", body)
        quant = f"{{{self.min_body_length},}}" if self.max_body_length is None else (
            f"{{{self.min_body_length},{self.max_body_length}}}"
        )
        cls = _char_class(body)
        pattern = f"(?<!{cls}){re.escape(self.prefix)}{cls}{quant}(?!{cls})"
        object.__setattr__(self, "_regex", re.compile(pattern))

    def finditer(self, line: str) -> Iterable[tuple[int, int]]:
        """Yield ``(start, end)`` spans of the whole token (prefix included) in ``line``."""
        for found in self._regex.finditer(line):
            yield found.span()


@dataclass(frozen=True)
class EntropyRule:
    """Report token-character runs that look random.

    A candidate is a run of at least ``min_length`` characters from the token
    alphabet (letters, digits, ``_``, ``-``, ``+``, ``/``) that contains at least
    one letter and one digit and has Shannon entropy of at least
    ``min_entropy`` bits per character.
    """

    name: str
    min_length: int
    min_entropy: float
    _regex: re.Pattern[str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        _check_name(self.name, "EntropyRule.name")
        _check_int(self.min_length, "EntropyRule.min_length", 1, MAX_TOKEN_LENGTH)
        entropy = self.min_entropy
        if type(entropy) not in (int, float):
            raise TypeError("EntropyRule.min_entropy must be a float")
        # Comparisons (rather than math.isfinite) keep huge ints and NaN safe.
        if not 0 <= entropy <= _MAX_ENTROPY:
            raise ValueError(f"EntropyRule.min_entropy must be within [0, {_MAX_ENTROPY:g}]")
        object.__setattr__(self, "min_entropy", float(entropy))
        cls = _char_class(frozenset(_ENTROPY_CHARS))
        pattern = f"(?<!{cls})(?P<token>{cls}{{{self.min_length},}})(?!{cls})"
        object.__setattr__(self, "_regex", re.compile(pattern))

    def finditer(self, line: str) -> Iterable[tuple[int, int]]:
        """Yield ``(start, end)`` spans of candidates that meet the rule."""
        for found in self._regex.finditer(line):
            token = found.group("token")
            if not (any(c.isalpha() for c in token) and any(c.isdigit() for c in token)):
                continue
            if shannon_entropy(token) >= self.min_entropy:
                yield found.span("token")


DEFAULT_PREFIX_RULES: tuple[PrefixRule, ...] = (
    PrefixRule("aws-access-key-id", "AKIA", 16, 16, _UPPER_DIGITS),
    PrefixRule("github-token", "ghp_", 36),
    PrefixRule("github-oauth-token", "gho_", 36),
    PrefixRule("slack-token", "xoxb-", 10),
    PrefixRule("api-secret-key", "sk-", 20),
)
DEFAULT_ENTROPY_RULE = EntropyRule("high-entropy-token", min_length=20, min_entropy=4.0)
DEFAULT_PATTERNS: tuple[PrefixRule | EntropyRule, ...] = (*DEFAULT_PREFIX_RULES, DEFAULT_ENTROPY_RULE)


@dataclass(frozen=True)
class LineRecord:
    """One line of text: ``path`` (non-empty), 1-based ``line_no`` and the ``text``."""

    path: str
    line_no: int
    text: str

    def __post_init__(self) -> None:
        if type(self.path) is not str or not self.path:
            raise ValueError("LineRecord.path must be a non-empty str")
        _check_int(self.line_no, "LineRecord.line_no", 1)
        if type(self.text) is not str:
            raise TypeError(f"LineRecord.text must be a str, not {type(self.text).__name__}")


@dataclass(frozen=True)
class Finding:
    """A reported token. ``column`` is 1-based; ``redacted_line`` never shows the token."""

    path: str
    line_no: int
    column: int
    rule: str
    redacted_line: str


def shannon_entropy(value: str) -> float:
    """Return the Shannon entropy of ``value`` in bits per character (0.0 when empty)."""
    if type(value) is not str:
        raise TypeError(f"value must be a str, not {type(value).__name__}")
    if not value:
        return 0.0
    total = len(value)
    return -sum(n / total * math.log2(n / total) for n in Counter(value).values())


def _check_patterns(patterns: object) -> tuple[PrefixRule | EntropyRule, ...]:
    if isinstance(patterns, (str, bytes)) or not isinstance(patterns, Sequence):
        raise TypeError("patterns must be a sequence of PrefixRule or EntropyRule")
    names: set[str] = set()
    for rule in patterns:
        if not isinstance(rule, (PrefixRule, EntropyRule)):
            raise TypeError(f"unsupported pattern type: {type(rule).__name__}")
        if rule.name in names:
            raise ValueError(f"duplicate rule name: {rule.name}")
        names.add(rule.name)
    return tuple(patterns)


def _check_allowlist(allowlist: object) -> frozenset[str]:
    if allowlist is None:
        return frozenset()
    if not isinstance(allowlist, (set, frozenset, tuple, list)):
        raise TypeError("allowlist must be a set, frozenset, tuple or list of str, or None")
    for token in allowlist:
        if type(token) is not str:
            raise TypeError(f"allowlist entries must be str, not {type(token).__name__}")
        if not token:
            raise ValueError("allowlist entries must be non-empty")
    return frozenset(allowlist)


def _check_records(records: object) -> tuple[LineRecord, ...]:
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise TypeError("records must be a sequence of LineRecord")
    for record in records:
        if not isinstance(record, LineRecord):
            raise TypeError(f"records must contain LineRecord, not {type(record).__name__}")
    return tuple(records)


def _scan_one(
    record: LineRecord,
    patterns: tuple[PrefixRule | EntropyRule, ...],
    allowlist: frozenset[str],
) -> list[tuple[int, int, str]]:
    """Return ``(start, end, rule)`` for each reported token on the line, in order."""
    line = record.text
    claimed: list[tuple[int, int, str]] = []
    # Prefix rules first so that they take precedence over entropy candidates.
    ordered = sorted(patterns, key=lambda r: isinstance(r, EntropyRule))
    for rule in ordered:
        for start, end in rule.finditer(line):
            if line[start:end] in allowlist:
                continue
            if any(start < c_end and c_start < end for c_start, c_end, _ in claimed):
                continue
            claimed.append((start, end, rule.name))
    return sorted(claimed)


def scan_lines(
    records: Sequence[LineRecord],
    patterns: Sequence[PrefixRule | EntropyRule] = DEFAULT_PATTERNS,
    allowlist: Iterable[str] | None = None,
) -> list[Finding]:
    """Scan ``records`` and return one :class:`Finding` per reported token.

    ``patterns`` defaults to :data:`DEFAULT_PATTERNS`; ``allowlist`` defaults to
    no allowlisted fixtures. Findings are sorted by ``(path, line_no, column, rule)``.
    """
    recs = _check_records(records)
    rules = _check_patterns(patterns)
    allowed = _check_allowlist(allowlist)
    findings: list[Finding] = []
    for record in recs:
        hits = _scan_one(record, rules, allowed)
        if not hits:
            continue
        redacted = _redact(record.text, [(s, e) for s, e, _ in hits])
        for start, _end, rule_name in hits:
            findings.append(Finding(record.path, record.line_no, start + 1, rule_name, redacted))
    return sorted(findings, key=lambda f: (f.path, f.line_no, f.column, f.rule))


def scan_text(
    path: str,
    text: str,
    patterns: Sequence[PrefixRule | EntropyRule] = DEFAULT_PATTERNS,
    allowlist: Iterable[str] | None = None,
) -> list[Finding]:
    """Scan the lines of ``text`` (split with ``str.splitlines``) reported under ``path``."""
    if type(text) is not str:
        raise TypeError(f"text must be a str, not {type(text).__name__}")
    records = [LineRecord(path, number, line) for number, line in enumerate(text.splitlines(), start=1)]
    return scan_lines(records, patterns, allowlist)


def _redact(line: str, spans: list[tuple[int, int]]) -> str:
    """Replace each ``(start, end)`` span of ``line`` with :data:`REDACTED`."""
    out: list[str] = []
    pos = 0
    for start, end in sorted(spans):
        if start < pos:
            continue
        out.append(line[pos:start])
        out.append(REDACTED)
        pos = end
    out.append(line[pos:])
    return "".join(out)
