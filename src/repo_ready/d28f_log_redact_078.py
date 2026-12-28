"""Redact secrets from structured JSON log records (variant d28f-078).

``redact_record(record)`` takes one decoded log record (a mapping with string
keys holding JSON values) and returns a redacted deep copy plus a list of what
was redacted. Two mechanisms apply:

- values stored under secret-named keys (``password``, ``apiKey``,
  ``Authorization``, ``session_token``, ...) are replaced wholesale;
- every other string value is scanned for bearer tokens, well-known API key
  shapes, ``key=value`` credential assignments, credentials embedded in URLs
  and email addresses, and only the matching spans are replaced.

``redact_json_line(line)`` does the same for one line of JSON text and rejects
malformed input (invalid JSON, non-object records, duplicate keys, ``NaN``).

Output is deterministic: object keys are emitted in sorted order, redactions
are reported in that traversal order with paths as RFC 6901 JSON Pointers, and
error messages never echo record contents. Only the standard library is used.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field

__all__ = [
    "DEFAULT_SENSITIVE_KEYS",
    "REDACTED",
    "LogRedactError",
    "Redaction",
    "RedactionPolicy",
    "RedactionResult",
    "redact_json_line",
    "redact_record",
]

REDACTED = "[REDACTED]"

# Fragments of a compacted (lower-cased, alphanumeric-only) key name that mark its value as secret.
DEFAULT_SENSITIVE_KEYS: tuple[str, ...] = (
    "apikey",
    "authorization",
    "cookie",
    "credential",
    "passwd",
    "password",
    "privatekey",
    "secret",
    "token",
)

KIND_KEY = "sensitive-key"
KIND_URL = "url-credentials"
KIND_BEARER = "bearer-token"
KIND_API_KEY = "api-key"
KIND_ASSIGNMENT = "credential-assignment"
KIND_EMAIL = "email"

_URL_CREDENTIALS = re.compile(r"\b(?P<prefix>[a-z][a-z0-9+.-]*://[^\s/:@]+:)(?P<value>[^\s/@]+)(?=@)", re.IGNORECASE)
_BEARER = re.compile(r"\b(?P<prefix>bearer\s+)(?P<value>[A-Za-z0-9\-._~+/]+=*)", re.IGNORECASE)
_API_KEY = re.compile(
    r"\b(?P<value>"
    r"(?:AKIA|ASIA)[0-9A-Z]{16}"  # AWS access key id
    r"|gh[oprsu]_[A-Za-z0-9]{36,}"  # GitHub token
    r"|xox[abposr]-[A-Za-z0-9-]{10,}"  # Slack token
    r"|sk-[A-Za-z0-9_-]{20,}"  # OpenAI-style secret key
    r")\b"
)
_ASSIGNMENT = re.compile(
    r"(?<![\w-])(?P<prefix>(?:api[_-]?key|access[_-]?token|auth[_-]?token|client[_-]?secret|passwd|password|secret|token)"
    r"\s*[=:]\s*)(?P<value>[^\s&,;\"']+)",
    re.IGNORECASE,
)
_EMAIL = re.compile(r"(?P<value>[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,})")

# Applied in order: URL credentials first so their ``@`` is not mistaken for an email address.
_TEXT_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (KIND_URL, _URL_CREDENTIALS),
    (KIND_BEARER, _BEARER),
    (KIND_API_KEY, _API_KEY),
    (KIND_ASSIGNMENT, _ASSIGNMENT),
    (KIND_EMAIL, _EMAIL),
)

JsonValue = None | bool | int | float | str | list["JsonValue"] | dict[str, "JsonValue"]


class LogRedactError(ValueError):
    """Raised for invalid policies and malformed log records."""


@dataclass(frozen=True)
class Redaction:
    """One redacted value: ``path`` is a JSON Pointer, ``kind`` names the rule that fired."""

    path: str
    kind: str


@dataclass(frozen=True)
class RedactionPolicy:
    """How to redact: secret key-name fragments, replacement text and nesting limit."""

    sensitive_keys: tuple[str, ...] = DEFAULT_SENSITIVE_KEYS
    placeholder: str = REDACTED
    max_depth: int = 32

    def __post_init__(self) -> None:
        if not isinstance(self.sensitive_keys, tuple):
            raise LogRedactError("sensitive_keys must be a tuple of strings")
        for fragment in self.sensitive_keys:
            if not isinstance(fragment, str) or not fragment:
                raise LogRedactError("sensitive_keys entries must be non-empty strings")
            if fragment != _compact(fragment):
                raise LogRedactError("sensitive_keys entries must be lower-case alphanumeric")
        if not isinstance(self.placeholder, str) or not self.placeholder:
            raise LogRedactError("placeholder must be a non-empty string")
        if isinstance(self.max_depth, bool) or not isinstance(self.max_depth, int) or self.max_depth < 1:
            raise LogRedactError("max_depth must be a positive integer")

    def is_sensitive_key(self, key: str) -> bool:
        compact = _compact(key)
        return any(fragment in compact for fragment in self.sensitive_keys)


@dataclass(frozen=True)
class RedactionResult:
    """The redacted copy of a record and the redactions applied, in key-sorted traversal order."""

    record: dict[str, JsonValue]
    redactions: tuple[Redaction, ...] = field(default=())

    @property
    def redacted(self) -> bool:
        return bool(self.redactions)

    def to_json(self) -> str:
        """Serialise ``record`` as compact JSON with sorted keys."""
        return json.dumps(self.record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def redact_record(record: Mapping[str, object], policy: RedactionPolicy | None = None) -> RedactionResult:
    """Return a redacted deep copy of ``record``; the input is never modified."""
    policy = RedactionPolicy() if policy is None else policy
    if not isinstance(policy, RedactionPolicy):
        raise LogRedactError("policy must be a RedactionPolicy")
    if not isinstance(record, Mapping):
        raise LogRedactError("record must be a mapping")
    redactions: list[Redaction] = []
    redacted = _redact_mapping(record, "", 1, policy, redactions)
    return RedactionResult(redacted, tuple(redactions))


def redact_json_line(line: str, policy: RedactionPolicy | None = None) -> RedactionResult:
    """Parse one JSON object log line and redact it with ``redact_record``."""
    if not isinstance(line, str):
        raise LogRedactError("line must be a string")
    if not line.strip():
        raise LogRedactError("line is empty")
    try:
        record = json.loads(line, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except json.JSONDecodeError:
        raise LogRedactError("line is not valid JSON") from None
    if not isinstance(record, dict):
        raise LogRedactError("line must hold a JSON object")
    return redact_record(record, policy)


def _compact(text: str) -> str:
    return "".join(ch for ch in text.lower() if ch.isalnum())


def _pointer(parent: str, token: str | int) -> str:
    return f"{parent}/{str(token).replace('~', '~0').replace('/', '~1')}"


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise LogRedactError("line has a duplicate object key")
        obj[key] = value
    return obj


def _reject_constant(name: str) -> object:
    raise LogRedactError(f"line holds non-finite number {name}")


def _redact_mapping(
    obj: Mapping[object, object], path: str, depth: int, policy: RedactionPolicy, out: list[Redaction]
) -> dict[str, JsonValue]:
    if depth > policy.max_depth:
        raise LogRedactError(f"record nesting exceeds max_depth {policy.max_depth} at {path or '/'}")
    for key in obj:
        if not isinstance(key, str):
            raise LogRedactError(f"object keys must be strings at {path or '/'}")
    result: dict[str, JsonValue] = {}
    for key in sorted(obj):  # type: ignore[type-var]  # keys are checked to be str above
        child = _pointer(path, key)
        value = obj[key]
        if value is not None and policy.is_sensitive_key(key):
            _check_json(value, child, depth + 1, policy)
            out.append(Redaction(child, KIND_KEY))
            result[key] = policy.placeholder
        else:
            result[key] = _redact_value(value, child, depth + 1, policy, out)
    return result


def _redact_value(value: object, path: str, depth: int, policy: RedactionPolicy, out: list[Redaction]) -> JsonValue:
    if isinstance(value, str):
        return _redact_text(value, path, policy, out)
    if isinstance(value, Mapping):
        return _redact_mapping(value, path, depth, policy, out)
    if isinstance(value, (list, tuple)):
        if depth > policy.max_depth:
            raise LogRedactError(f"record nesting exceeds max_depth {policy.max_depth} at {path}")
        return [_redact_value(item, _pointer(path, index), depth + 1, policy, out) for index, item in enumerate(value)]
    _check_scalar(value, path)
    return value  # type: ignore[return-value]  # validated JSON scalar


def _check_json(value: object, path: str, depth: int, policy: RedactionPolicy) -> None:
    """Validate a value that is about to be replaced, so malformed records fail consistently."""
    _redact_value(value, path, depth, policy, [])


def _check_scalar(value: object, path: str) -> None:
    if value is None or isinstance(value, (bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise LogRedactError(f"non-finite number at {path}")
        return
    raise LogRedactError(f"unsupported value type {type(value).__name__} at {path}")


def _redact_text(text: str, path: str, policy: RedactionPolicy, out: list[Redaction]) -> str:
    kinds: set[str] = set()
    for kind, pattern in _TEXT_RULES:

        def replace(match: re.Match[str], kind: str = kind) -> str:
            if match.group("value") == policy.placeholder:
                return match.group(0)
            kinds.add(kind)
            prefix = match.groupdict().get("prefix") or ""
            return prefix + policy.placeholder

        text = pattern.sub(replace, text)
    out.extend(Redaction(path, kind) for kind in sorted(kinds))
    return text
