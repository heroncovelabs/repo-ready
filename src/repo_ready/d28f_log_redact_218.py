"""Deterministic redaction of credentials in structured JSON log records (variant d28f-218).

The module is stdlib-only and offline. It redacts, in a fixed rule order:

- ``url_credentials``: ``user:password@`` userinfo in URLs;
- ``bearer_token``: the token following a ``Bearer`` scheme word;
- ``credential_assignment``: ``password=...``, ``api_key: ...``, ``secret=...`` and
  similar assignments (quoted values are redacted as a whole);
- ``api_key``: well-known key shapes (``sk-``/``pk-``/``rk-`` keys, AWS access key ids,
  GitHub ``gh?_`` tokens, Slack ``xox?-`` tokens);
- ``email``: email addresses;
- ``sensitive_key``: string values stored under keys whose name denotes a credential.

Public API:

- :func:`redact_text` redacts one string and returns a :class:`RedactionResult`.
- :func:`redact_record` redacts a structured record (nested mappings, sequences and
  scalars) and returns a :class:`RedactionResult` whose ``record`` has keys sorted.
- :func:`redact_json_line` parses one JSON object, redacts it and returns the
  canonical serialization (sorted keys, compact separators) with a report.

Input validation: wrong types raise :class:`TypeError`; wrong values (malformed JSON,
non-object JSON, non-finite numbers, excessive nesting, non-string keys in JSON)
raise :class:`ValueError`. Inputs are never mutated.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

REDACTED = "[REDACTED]"
REDACTED_EMAIL = "[REDACTED_EMAIL]"
MAX_DEPTH = 64
MAX_JSON_CHARS = 1_000_000

RULE_URL_CREDENTIALS = "url_credentials"
RULE_BEARER_TOKEN = "bearer_token"
RULE_CREDENTIAL_ASSIGNMENT = "credential_assignment"
RULE_API_KEY = "api_key"
RULE_EMAIL = "email"
RULE_SENSITIVE_KEY = "sensitive_key"

RULE_IDS: tuple[str, ...] = (
    RULE_URL_CREDENTIALS,
    RULE_BEARER_TOKEN,
    RULE_CREDENTIAL_ASSIGNMENT,
    RULE_API_KEY,
    RULE_EMAIL,
    RULE_SENSITIVE_KEY,
)

_URL_CREDENTIALS_RE = re.compile(r"\b([A-Za-z][A-Za-z0-9+.\-]*://)[^\s/@]+@")
_BEARER_RE = re.compile(r"\bBearer\s+[A-Za-z0-9\-._~+/]{8,}=*", re.IGNORECASE)
_CREDENTIAL_ASSIGNMENT_RE = re.compile(
    r"(?P<key>\b(?:api[_-]?key|apikey|access[_-]?token|auth[_-]?token|client[_-]?secret"
    r"|secret|password|passwd)\s*[:=]\s*)"
    r"(?:(?P<q>[\"'])(?!\[REDACTED\](?P=q))[^\"'\r\n]*(?P=q)"
    r"|(?!\[REDACTED\])[^\s,;&}\"']+)",
    re.IGNORECASE,
)
_API_KEY_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:sk|pk|rk)-[A-Za-z0-9_\-]{16,}"
    r"|(?<![A-Za-z0-9])AKIA[0-9A-Z]{16}(?![A-Za-z0-9])"
    r"|(?<![A-Za-z0-9_])gh[opsur]_[A-Za-z0-9]{20,}"
    r"|(?<![A-Za-z0-9_])xox[abposr]-[A-Za-z0-9\-]{10,}"
)
_EMAIL_RE = re.compile(
    r"[A-Za-z0-9._%+\-]{1,64}@[A-Za-z0-9\-]{1,63}(?:\.[A-Za-z0-9\-]{1,63})*\.[A-Za-z]{2,24}"
)
_SENSITIVE_KEY_RE = re.compile(
    r"password|passwd|secret|token|api[_-]?key|authorization|credential", re.IGNORECASE
)


@dataclass(frozen=True)
class RuleCount:
    """How many times one redaction rule fired."""

    rule_id: str
    count: int


@dataclass(frozen=True)
class RedactionReport:
    """Per-rule hit counts, sorted by rule id; rules that did not fire are omitted."""

    counts: tuple[RuleCount, ...] = ()

    @property
    def total(self) -> int:
        """Total number of redactions across all rules."""
        return sum(item.count for item in self.counts)

    def count_for(self, rule_id: str) -> int:
        """Return how often ``rule_id`` fired (0 when it did not)."""
        for item in self.counts:
            if item.rule_id == rule_id:
                return item.count
        return 0


@dataclass(frozen=True)
class RedactionResult:
    """Redacted payload together with the report describing what was replaced.

    ``value`` is a ``str`` for :func:`redact_text` and :func:`redact_json_line`, and a
    ``dict`` (keys sorted) for :func:`redact_record`.
    """

    value: Any
    report: RedactionReport


class _Counter:
    """Mutable hit accumulator used while a single redaction runs."""

    def __init__(self) -> None:
        self._hits: dict[str, int] = {}

    def add(self, rule_id: str, n: int = 1) -> None:
        if n:
            self._hits[rule_id] = self._hits.get(rule_id, 0) + n

    def report(self) -> RedactionReport:
        return RedactionReport(
            tuple(RuleCount(rid, self._hits[rid]) for rid in RULE_IDS if rid in self._hits)
        )


def _sub(pattern: re.Pattern[str], repl: Any, text: str, counter: _Counter, rule_id: str) -> str:
    new, n = pattern.subn(repl, text)
    counter.add(rule_id, n)
    return new


def _redact_string(text: str, counter: _Counter) -> str:
    text = _sub(_URL_CREDENTIALS_RE, r"\1" + REDACTED + "@", text, counter, RULE_URL_CREDENTIALS)
    text = _sub(_BEARER_RE, "Bearer " + REDACTED, text, counter, RULE_BEARER_TOKEN)

    def assignment(match: re.Match[str]) -> str:
        quote = match.group("q") or ""
        return match.group("key") + quote + REDACTED + quote

    text = _sub(_CREDENTIAL_ASSIGNMENT_RE, assignment, text, counter, RULE_CREDENTIAL_ASSIGNMENT)
    text = _sub(_API_KEY_RE, REDACTED, text, counter, RULE_API_KEY)
    text = _sub(_EMAIL_RE, REDACTED_EMAIL, text, counter, RULE_EMAIL)
    return text


def redact_text(text: str) -> RedactionResult:
    """Redact credentials and email addresses in ``text``.

    Returns a :class:`RedactionResult` whose ``value`` is the redacted ``str``.
    Raises :class:`TypeError` if ``text`` is not a ``str``.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")
    counter = _Counter()
    redacted = _redact_string(text, counter)
    return RedactionResult(redacted, counter.report())


def redact_record(record: Mapping[str, Any]) -> RedactionResult:
    """Redact a structured log record and return it with sorted keys.

    ``record`` must be a mapping with ``str`` keys whose values are ``str``, ``bool``,
    ``int``, finite ``float``, ``None``, or nested mappings/sequences of those.
    Raises :class:`TypeError` for other types and :class:`ValueError` for non-finite
    floats, nesting deeper than :data:`MAX_DEPTH`, or cyclic containers.
    The input is not modified.
    """
    if not isinstance(record, Mapping):
        raise TypeError(f"record must be a mapping, not {type(record).__name__}")
    counter = _Counter()
    redacted = _redact_node(record, counter, depth=0, active=set())
    return RedactionResult(redacted, counter.report())


def redact_json_line(line: str) -> RedactionResult:
    """Parse one JSON object, redact it and return its canonical serialization.

    The ``value`` of the result is ``json.dumps`` output with sorted keys and compact
    separators, so equal records always serialize identically. Raises :class:`TypeError`
    if ``line`` is not a ``str`` and :class:`ValueError` if it is empty, too long,
    not valid JSON, not a JSON object, or contains non-finite numbers.
    """
    if not isinstance(line, str):
        raise TypeError(f"line must be str, not {type(line).__name__}")
    if not line.strip():
        raise ValueError("line is empty")
    if len(line) > MAX_JSON_CHARS:
        raise ValueError(f"line exceeds {MAX_JSON_CHARS} characters")
    try:
        parsed = json.loads(line, parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON: {exc.msg}") from exc
    except RecursionError as exc:
        raise ValueError("JSON nesting is too deep") from exc
    if not isinstance(parsed, dict):
        raise ValueError("JSON line must be an object")
    result = redact_record(parsed)
    serialized = json.dumps(result.value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return RedactionResult(serialized, result.report)


def _reject_constant(name: str) -> Any:
    raise ValueError(f"non-finite JSON number is not allowed: {name}")


def _redact_node(node: Any, counter: _Counter, depth: int, active: set[int]) -> Any:
    if depth > MAX_DEPTH:
        raise ValueError(f"record nesting exceeds {MAX_DEPTH} levels")
    if node is None or isinstance(node, bool | int):
        return node
    if isinstance(node, float):
        if not math.isfinite(node):
            raise ValueError("non-finite float values are not allowed")
        return node
    if isinstance(node, str):
        return _redact_string(node, counter)
    if isinstance(node, Mapping):
        return _redact_mapping(node, counter, depth, active)
    if isinstance(node, Sequence) and not isinstance(node, bytes | bytearray):
        return _redact_sequence(node, counter, depth, active)
    raise TypeError(f"unsupported record value of type {type(node).__name__}")


def _enter(node: Any, active: set[int]) -> int:
    marker = id(node)
    if marker in active:
        raise ValueError("record contains a cycle")
    active.add(marker)
    return marker


def _redact_mapping(
    node: Mapping[Any, Any], counter: _Counter, depth: int, active: set[int]
) -> dict[str, Any]:
    marker = _enter(node, active)
    try:
        out: dict[str, Any] = {}
        for key in node:
            if not isinstance(key, str):
                raise TypeError(f"record keys must be str, not {type(key).__name__}")
        for key in sorted(node):
            value = node[key]
            if isinstance(value, str) and value != REDACTED and _SENSITIVE_KEY_RE.search(key):
                counter.add(RULE_SENSITIVE_KEY)
                out[key] = REDACTED
            else:
                out[key] = _redact_node(value, counter, depth + 1, active)
        return out
    finally:
        active.discard(marker)


def _redact_sequence(
    node: Sequence[Any], counter: _Counter, depth: int, active: set[int]
) -> list[Any]:
    marker = _enter(node, active)
    try:
        return [_redact_node(item, counter, depth + 1, active) for item in node]
    finally:
        active.discard(marker)


__all__ = [
    "MAX_DEPTH",
    "MAX_JSON_CHARS",
    "REDACTED",
    "REDACTED_EMAIL",
    "RULE_IDS",
    "RedactionReport",
    "RedactionResult",
    "RuleCount",
    "redact_json_line",
    "redact_record",
    "redact_text",
]
