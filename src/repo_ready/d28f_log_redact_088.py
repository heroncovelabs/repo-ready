"""Deterministic redaction of secrets in structured JSON log records (variant d28f-088).

Stdlib only. Redacts bearer tokens, API keys / credential key-value pairs,
vendor-style tokens, URL user:password pairs and email addresses. Records are
validated strictly before any work is done.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Final

__all__ = [
    "MAX_DEPTH",
    "REDACTED",
    "SENSITIVE_KEYS",
    "RedactedRecord",
    "RedactedText",
    "RedactionKind",
    "redact_json_line",
    "redact_record",
    "redact_text",
]

REDACTED: Final[str] = "[REDACTED]"
MAX_DEPTH: Final[int] = 32

RedactionKind = str

KIND_VENDOR_TOKEN: Final[RedactionKind] = "vendor_token"
KIND_BEARER: Final[RedactionKind] = "bearer_token"
KIND_CREDENTIAL_PAIR: Final[RedactionKind] = "credential_pair"
KIND_URL_CREDENTIALS: Final[RedactionKind] = "url_credentials"
KIND_EMAIL: Final[RedactionKind] = "email"
KIND_SENSITIVE_KEY: Final[RedactionKind] = "sensitive_key"

# Normalised key names (lower case, '-' replaced by '_') whose values are always redacted.
SENSITIVE_KEYS: Final[frozenset[str]] = frozenset(
    {
        "access_token",
        "api_key",
        "apikey",
        "authorization",
        "client_secret",
        "credential",
        "credentials",
        "password",
        "passwd",
        "private_key",
        "refresh_token",
        "secret",
        "token",
        "x_api_key",
    }
)

_VENDOR_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_-])(?:"
    r"sk-[A-Za-z0-9_-]{16,}"
    r"|ghp_[A-Za-z0-9]{20,}"
    r"|AKIA[0-9A-Z]{16}"
    r"|xox[bpaors]-[A-Za-z0-9-]{10,}"
    r")(?![A-Za-z0-9_-])"
)
_BEARER_RE = re.compile(r"(?i)\b(bearer)\s+[A-Za-z0-9._~+/-]+=*")
_CREDENTIAL_PAIR_RE = re.compile(
    r"(?i)(\b(?:api[_-]?key|access[_-]?token|refresh[_-]?token|client[_-]?secret"
    r"|secret|password|passwd|token)[\"']?\s*[:=]\s*)"
    r"(\"[^\"]*\"|'[^']*'|[^\s\"',;&}]+)"
)
_URL_CREDENTIALS_RE = re.compile(r"(?i)\b([a-z][a-z0-9+.-]*://)[^\s/@:]+:[^\s/@]+@")
_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}"
)


@dataclass(frozen=True)
class RedactedText:
    """Result of redacting a plain string."""

    text: str
    counts: tuple[tuple[RedactionKind, int], ...]

    @property
    def total(self) -> int:
        return sum(n for _, n in self.counts)


@dataclass(frozen=True)
class RedactedRecord:
    """Result of redacting a structured record. ``record`` is a new dict; the input is never mutated."""

    record: dict[str, Any]
    counts: tuple[tuple[RedactionKind, int], ...]

    @property
    def total(self) -> int:
        return sum(n for _, n in self.counts)


@dataclass(frozen=True)
class _Rule:
    kind: RedactionKind
    pattern: re.Pattern[str]
    replace: Callable[[re.Match[str]], str | None]


def _replace_whole(m: re.Match[str]) -> str:
    return REDACTED


def _replace_bearer(m: re.Match[str]) -> str:
    return f"{m.group(1)} {REDACTED}"


def _replace_credential_pair(m: re.Match[str]) -> str | None:
    value = m.group(2)
    if value.strip("\"'") == REDACTED:
        return None
    quote = value[0] if value[0] in "\"'" else ""
    return f"{m.group(1)}{quote}{REDACTED}{quote}"


def _replace_url_credentials(m: re.Match[str]) -> str:
    return f"{m.group(1)}{REDACTED}@"


_RULES: Final[tuple[_Rule, ...]] = (
    _Rule(KIND_VENDOR_TOKEN, _VENDOR_TOKEN_RE, _replace_whole),
    _Rule(KIND_BEARER, _BEARER_RE, _replace_bearer),
    _Rule(KIND_CREDENTIAL_PAIR, _CREDENTIAL_PAIR_RE, _replace_credential_pair),
    _Rule(KIND_URL_CREDENTIALS, _URL_CREDENTIALS_RE, _replace_url_credentials),
    _Rule(KIND_EMAIL, _EMAIL_RE, _replace_whole),
)


def _apply_rule(rule: _Rule, text: str, counts: dict[RedactionKind, int]) -> str:
    pieces: list[str] = []
    last = 0
    hits = 0
    for m in rule.pattern.finditer(text):
        replacement = rule.replace(m)
        if replacement is None:
            continue
        pieces.append(text[last : m.start()])
        pieces.append(replacement)
        last = m.end()
        hits += 1
    if hits == 0:
        return text
    pieces.append(text[last:])
    counts[rule.kind] = counts.get(rule.kind, 0) + hits
    return "".join(pieces)


def _freeze_counts(counts: Mapping[RedactionKind, int]) -> tuple[tuple[RedactionKind, int], ...]:
    return tuple(sorted((k, v) for k, v in counts.items() if v > 0))


def _check_str(value: object, name: str) -> str:
    if type(value) is not str:
        raise TypeError(f"{name} must be str, got {type(value).__name__}")
    return value


def redact_text(text: str) -> RedactedText:
    """Redact secrets from a plain string.

    Raises TypeError if ``text`` is not a str.
    """
    _check_str(text, "text")
    counts: dict[RedactionKind, int] = {}
    result = text
    for rule in _RULES:
        result = _apply_rule(rule, result, counts)
    return RedactedText(text=result, counts=_freeze_counts(counts))


def _redact_value(value: object, counts: dict[RedactionKind, int], depth: int, path: str) -> Any:
    if depth > MAX_DEPTH:
        raise ValueError(f"record nesting exceeds MAX_DEPTH={MAX_DEPTH} at {path}")
    if value is None or type(value) is bool or type(value) is int:
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError(f"non-finite float at {path}")
        return value
    if type(value) is str:
        result = redact_text(value)
        _track(result, counts)
        return result.text
    if isinstance(value, Mapping):
        return _redact_mapping(value, counts, depth + 1, path)
    if type(value) in (list, tuple):
        return [_redact_value(item, counts, depth + 1, f"{path}[{i}]") for i, item in enumerate(value)]
    raise TypeError(f"unsupported value type {type(value).__name__} at {path}")


def _track(result: RedactedText, counts: dict[RedactionKind, int]) -> None:
    for kind, n in result.counts:
        counts[kind] = counts.get(kind, 0) + n


def _normalise_key(key: str) -> str:
    return key.lower().replace("-", "_")


def _redact_mapping(
    mapping: Mapping[Any, Any], counts: dict[RedactionKind, int], depth: int, path: str
) -> dict[str, Any]:
    if depth > MAX_DEPTH:
        raise ValueError(f"record nesting exceeds MAX_DEPTH={MAX_DEPTH} at {path}")
    out: dict[str, Any] = {}
    for key in mapping:
        if type(key) is not str:
            raise TypeError(f"record keys must be str, got {type(key).__name__} at {path}")
    for key, value in mapping.items():
        child_path = f"{path}.{key}" if path else key
        if _normalise_key(key) in SENSITIVE_KEYS and value is not None:
            counts[KIND_SENSITIVE_KEY] = counts.get(KIND_SENSITIVE_KEY, 0) + 1
            out[key] = REDACTED
            continue
        out[key] = _redact_value(value, counts, depth, child_path)
    return out


def redact_record(record: Mapping[str, Any]) -> RedactedRecord:
    """Redact a structured log record (a mapping with str keys and JSON-like values).

    Values under sensitive keys (e.g. ``password``, ``authorization``) are replaced
    entirely. String values are scanned for bearer tokens, credential pairs,
    vendor tokens, URL credentials and emails.

    Raises TypeError for a non-mapping record, non-str keys, or unsupported value
    types; ValueError for non-finite floats or nesting deeper than MAX_DEPTH.
    """
    if not isinstance(record, Mapping):
        raise TypeError(f"record must be a mapping, got {type(record).__name__}")
    counts: dict[RedactionKind, int] = {}
    out = _redact_mapping(record, counts, 0, "")
    return RedactedRecord(record=out, counts=_freeze_counts(counts))


def _reject_constant(name: str) -> Any:
    raise ValueError(f"non-finite JSON constant {name} is not allowed")


def redact_json_line(line: str) -> RedactedRecord:
    """Parse one JSON log line (a JSON object) and redact it.

    Raises TypeError if ``line`` is not a str; ValueError if it is not valid JSON,
    is not a JSON object, or contains non-finite numbers.
    """
    _check_str(line, "line")
    try:
        parsed = json.loads(line, parse_constant=_reject_constant)
    except RecursionError as exc:
        raise ValueError("JSON line nesting is too deep") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"JSON log line must be an object, got {type(parsed).__name__}")
    return redact_record(parsed)
