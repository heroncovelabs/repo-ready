"""Scan text lines for credential-shaped tokens (variant d28d-118).

``scan_lines(lines, rules=..., allowlist=...)`` checks each line against two
kinds of token rules:

- :class:`PrefixRule`: a fixed prefix (for example an AWS access key id or a
  Slack token prefix) followed by at least ``min_body_length`` token characters;
- :class:`EntropyRule`: a run of at least ``min_length`` token characters that
  contains both a letter and a digit and whose Shannon entropy reaches
  ``min_entropy`` bits per character.

Rules are applied in the order given; a span claimed by an earlier rule (or by
an allowlisted fixture) is not reported again by a later rule. Tokens whose
exact text appears in ``allowlist`` are treated as known fixtures and never
reported.

Each :class:`Finding` carries the 1-based line and column of the token and the
whole line with every reported token replaced by ``[REDACTED:<rule>]``, so raw
secret values never appear in results. Results are sorted by line, column and
rule name, and the module uses only the Python standard library.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from typing import Union

__all__ = [
    "DEFAULT_RULES",
    "MAX_TOKEN_LENGTH",
    "EntropyRule",
    "Finding",
    "PrefixRule",
    "Rule",
    "redact_text",
    "scan_lines",
]

MAX_TOKEN_LENGTH = 4096
MAX_ENTROPY_BITS = 8.0
REDACTION_TEMPLATE = "[REDACTED:{rule}]"

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_TOKEN_CHARS = r"A-Za-z0-9_\-"
_ENTROPY_CHARS = r"A-Za-z0-9+/_\-"


@dataclass(frozen=True)
class PrefixRule:
    """Match ``prefix`` followed by at least ``min_body_length`` token characters."""

    name: str
    prefix: str
    min_body_length: int = 16

    def __post_init__(self) -> None:
        _check_name(self.name)
        if not isinstance(self.prefix, str):
            raise TypeError(f"prefix must be str, not {type(self.prefix).__name__}")
        if not self.prefix or not self.prefix.isprintable() or any(c.isspace() for c in self.prefix):
            raise ValueError("prefix must be a non-empty run of printable, non-space characters")
        _check_length("min_body_length", self.min_body_length)


@dataclass(frozen=True)
class EntropyRule:
    """Match token runs of ``min_length`` characters with entropy >= ``min_entropy``.

    Candidates must contain at least one letter and one digit.
    """

    name: str
    min_length: int = 20
    min_entropy: float = 3.5

    def __post_init__(self) -> None:
        _check_name(self.name)
        _check_length("min_length", self.min_length)
        entropy = self.min_entropy
        if isinstance(entropy, bool) or not isinstance(entropy, (int, float)):
            raise TypeError(f"min_entropy must be a number, not {type(entropy).__name__}")
        # Comparing before converting keeps huge ints from overflowing float();
        # NaN fails the chained comparison as well.
        if not 0 <= entropy <= MAX_ENTROPY_BITS:
            raise ValueError(f"min_entropy must be between 0 and {MAX_ENTROPY_BITS:g}")
        object.__setattr__(self, "min_entropy", float(entropy))


def _check_name(name: object) -> None:
    if not isinstance(name, str):
        raise TypeError(f"name must be str, not {type(name).__name__}")
    if not _NAME_RE.fullmatch(name):
        raise ValueError(f"name must match {_NAME_RE.pattern!r}: {name!r}")


def _check_length(field_name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field_name} must be int, not {type(value).__name__}")
    if not 1 <= value <= MAX_TOKEN_LENGTH:
        raise ValueError(f"{field_name} must be between 1 and {MAX_TOKEN_LENGTH}")


def _check_lines(lines: object) -> None:
    if not isinstance(lines, (list, tuple)):
        raise TypeError(f"lines must be a list or tuple, not {type(lines).__name__}")
    for index, text in enumerate(lines):
        if not isinstance(text, str):
            raise TypeError(f"lines[{index}] must be str, not {type(text).__name__}")
        if "\n" in text or "\r" in text:
            raise ValueError(f"lines[{index}] must not contain line terminators")


def _check_rules(rules: object) -> tuple[Rule, ...]:
    if not isinstance(rules, (list, tuple)):
        raise TypeError(f"rules must be a list or tuple, not {type(rules).__name__}")
    if not rules:
        raise ValueError("rules must not be empty")
    names: set[str] = set()
    for rule in rules:
        if not isinstance(rule, (PrefixRule, EntropyRule)):
            raise TypeError(f"rules must hold PrefixRule or EntropyRule, not {type(rule).__name__}")
        if rule.name in names:
            raise ValueError(f"duplicate rule name: {rule.name!r}")
        names.add(rule.name)
    return tuple(rules)


def _check_allowlist(allowlist: object) -> frozenset[str]:
    if allowlist is None:
        return frozenset()
    if isinstance(allowlist, (str, bytes)) or not isinstance(allowlist, Iterable):
        raise TypeError(f"allowlist must be an iterable of str, not {type(allowlist).__name__}")
    entries: set[str] = set()
    for item in allowlist:
        if not isinstance(item, str):
            raise TypeError(f"allowlist entries must be str, not {type(item).__name__}")
        if not item:
            raise ValueError("allowlist entries must not be empty")
        entries.add(item)
    return frozenset(entries)


Rule = Union[PrefixRule, EntropyRule]

DEFAULT_RULES: tuple[Rule, ...] = (
    PrefixRule("aws-access-key-id", "AKIA", min_body_length=16),
    PrefixRule("github-token", "ghp_", min_body_length=36),
    PrefixRule("slack-token", "xoxb-", min_body_length=10),
    EntropyRule("high-entropy-token", min_length=20, min_entropy=3.5),
)


@dataclass(frozen=True)
class Finding:
    """A reported token: 1-based ``line_number`` and ``column``, the rule name,
    and the whole line with every reported token redacted."""

    line_number: int
    column: int
    rule: str
    redacted_line: str


def scan_lines(
    lines: list[str] | tuple[str, ...],
    *,
    rules: tuple[Rule, ...] | list[Rule] = DEFAULT_RULES,
    allowlist: Iterable[str] | None = None,
) -> tuple[Finding, ...]:
    """Return findings for ``lines`` sorted by line number, column and rule name.

    ``lines`` must be a list or tuple of strings without line terminators.
    ``rules`` must be a non-empty list or tuple of unique-named rules.
    ``allowlist`` is ``None`` or an iterable of non-empty token strings that
    are exempt from every rule. Raises :class:`TypeError` for wrong types and
    :class:`ValueError` for wrong values.
    """
    _check_lines(lines)
    rule_list = _check_rules(rules)
    allowed = _check_allowlist(allowlist)

    findings: list[Finding] = []
    for line_number, text in enumerate(lines, start=1):
        findings.extend(_scan_line(line_number, text, rule_list, allowed))
    findings.sort(key=lambda f: (f.line_number, f.column, f.rule))
    return tuple(findings)


def redact_text(text: str, spans: Iterable[tuple[int, int, str]]) -> str:
    """Replace each ``(start, end, rule)`` span of ``text`` with a redaction marker.

    Spans must be non-overlapping and lie within ``text``.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")
    ordered = sorted(spans)
    pieces: list[str] = []
    cursor = 0
    for start, end, rule in ordered:
        if not (cursor <= start < end <= len(text)):
            raise ValueError(f"invalid or overlapping span ({start}, {end})")
        pieces.append(text[cursor:start])
        pieces.append(REDACTION_TEMPLATE.format(rule=rule))
        cursor = end
    pieces.append(text[cursor:])
    return "".join(pieces)


def _scan_line(line_number: int, text: str, rules: tuple[Rule, ...], allowed: frozenset[str]) -> list[Finding]:
    claimed: list[tuple[int, int]] = []
    reported: list[tuple[int, int, str]] = []
    for rule in rules:
        for found in _compile(rule).finditer(text):
            start, end = found.span()
            token = found.group()
            if any(start < c_end and c_start < end for c_start, c_end in claimed):
                continue
            if token in allowed:
                claimed.append((start, end))
                continue
            if isinstance(rule, EntropyRule) and not _is_high_entropy(token, rule.min_entropy):
                continue
            claimed.append((start, end))
            reported.append((start, end, rule.name))

    if not reported:
        return []
    redacted = redact_text(text, reported)
    return [Finding(line_number, start + 1, rule_name, redacted) for start, _, rule_name in sorted(reported)]


@lru_cache(maxsize=None)
def _compile(rule: Rule) -> re.Pattern[str]:
    if isinstance(rule, PrefixRule):
        return re.compile(
            rf"(?<![{_TOKEN_CHARS}]){re.escape(rule.prefix)}[{_TOKEN_CHARS}]{{{rule.min_body_length},}}"
            rf"(?![{_TOKEN_CHARS}])"
        )
    return re.compile(
        rf"(?<![{_ENTROPY_CHARS}])[{_ENTROPY_CHARS}]{{{rule.min_length},}}={{0,2}}(?![{_ENTROPY_CHARS}=])"
    )


def _is_high_entropy(token: str, threshold: float) -> bool:
    if not (any(c.isalpha() for c in token) and any(c.isdigit() for c in token)):
        return False
    return _shannon_entropy(token) >= threshold


def _shannon_entropy(value: str) -> float:
    total = len(value)
    return -sum(n / total * math.log2(n / total) for n in Counter(value).values())

