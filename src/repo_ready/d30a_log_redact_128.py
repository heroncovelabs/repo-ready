"""Deterministic redaction of secrets in structured JSON log records.

``redact_record`` walks a JSON-compatible log record and removes:

- values stored under sensitive keys (``password``, ``api_key``,
  ``Authorization`` and so on; matching ignores case and treats ``-`` as
  ``_``);
- bearer tokens (``Bearer <token>``) inside string values;
- well-known API key formats (AWS access key ids, GitHub, Slack and
  ``sk-`` style secret keys);
- ``key=value`` / ``key: value`` credentials embedded in free text;
- user credentials in URLs (``scheme://user:pass@host``);
- email addresses.

Records are validated strictly: the root must be a ``dict`` with string keys
and every value must be a JSON type (``None``, ``bool``, ``int``, finite
``float``, ``str``, ``list`` or ``dict``).  Output is deterministic: object
keys are emitted in sorted order and redactions are reported in traversal
order, each identified by an RFC 6901 JSON Pointer.
"""

from __future__ import annotations

import functools
import json
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "DEFAULT_PLACEHOLDER",
    "DEFAULT_SENSITIVE_KEYS",
    "LogRedactError",
    "Redaction",
    "RedactionConfig",
    "RedactionResult",
    "redact_json_line",
    "redact_record",
    "redact_text",
]

DEFAULT_PLACEHOLDER = "[REDACTED]"
DEFAULT_SENSITIVE_KEYS = frozenset(
    {
        "access_token",
        "api_key",
        "apikey",
        "auth_token",
        "authorization",
        "client_secret",
        "cookie",
        "credentials",
        "passwd",
        "password",
        "private_key",
        "refresh_token",
        "secret",
        "set_cookie",
        "token",
    }
)
MAX_DEPTH_LIMIT = 256

_PLACEHOLDER_RE = re.compile(r"[^\x00-\x1f\x7f]{1,64}")
_SENSITIVE_KEY_RE = re.compile(r"[a-z0-9]+(?:_[a-z0-9]+)*")

_URL_CREDENTIAL_RE = re.compile(r"(?P<prefix>\b[A-Za-z][A-Za-z0-9+.-]*://)[^\s/@:]+:[^\s/@]+@")
_BEARER_RE = re.compile(r"\b(?P<scheme>bearer)\s+[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE)
_KEY_VALUE_TEMPLATE = (
    r"(?P<key>\b[A-Za-z0-9_-]*(?:password|passwd|pwd|secret|token|api[_-]?key))"
    r"(?P<sep>\s*[:=]\s*)(?!bearer\s){skip}[^\s,;&\"']+"
)
_API_KEY_RE = re.compile(
    r"\b(?:AKIA[0-9A-Z]{16}"
    r"|gh[pousr]_[A-Za-z0-9]{36,}"
    r"|xox[abprs]-[A-Za-z0-9-]{10,}"
    r"|sk-[A-Za-z0-9_-]{20,})\b"
)
_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b"
)


class LogRedactError(ValueError):
    """Raised when a record, line or configuration is malformed."""


@dataclass(frozen=True)
class RedactionConfig:
    """Options controlling what is redacted and how."""

    placeholder: str = DEFAULT_PLACEHOLDER
    sensitive_keys: frozenset[str] = DEFAULT_SENSITIVE_KEYS
    redact_emails: bool = True
    max_depth: int = 32

    def __post_init__(self) -> None:
        if not isinstance(self.placeholder, str) or not _PLACEHOLDER_RE.fullmatch(self.placeholder):
            raise LogRedactError("placeholder must be 1-64 printable characters")
        if _redact_string(self.placeholder, DEFAULT_PLACEHOLDER, redact_emails=True)[1]:
            raise LogRedactError("placeholder must not itself look like a secret")
        if isinstance(self.sensitive_keys, (str, bytes, Mapping)) or not isinstance(
            self.sensitive_keys, Iterable
        ):
            raise LogRedactError("sensitive_keys must be an iterable of strings")
        keys = tuple(self.sensitive_keys)
        for key in keys:
            if not isinstance(key, str) or len(key) > 64 or not _SENSITIVE_KEY_RE.fullmatch(key):
                raise LogRedactError(
                    f"invalid sensitive key {key!r}: use lowercase snake_case, at most 64 characters"
                )
        object.__setattr__(self, "sensitive_keys", frozenset(keys))
        if not isinstance(self.redact_emails, bool):
            raise LogRedactError("redact_emails must be a bool")
        if (
            isinstance(self.max_depth, bool)
            or not isinstance(self.max_depth, int)
            or not 1 <= self.max_depth <= MAX_DEPTH_LIMIT
        ):
            raise LogRedactError(f"max_depth must be an int between 1 and {MAX_DEPTH_LIMIT}")


@dataclass(frozen=True)
class Redaction:
    """One redaction: where it happened and which rule fired."""

    path: str
    kind: str


@dataclass(frozen=True)
class RedactionResult:
    """A redacted record plus the redactions applied, in traversal order."""

    record: dict[str, Any]
    redactions: tuple[Redaction, ...] = field(default_factory=tuple)


# Ordered (kind, pattern, replacement) rules applied to every string value.
# URL credentials run before emails so ``user:pass@host`` is not half
# matched as an address; bearer tokens run before ``key=value`` pairs so
# ``token: Bearer x`` is redacted once.  Values that already are the
# placeholder are skipped so redaction is idempotent.
@functools.lru_cache(maxsize=32)
def _rules(placeholder: str, redact_emails: bool) -> tuple[tuple[str, re.Pattern[str], str], ...]:
    escaped = placeholder.replace("\\", "\\\\")
    skip = rf"(?!{re.escape(placeholder)}(?:[\s,;&\"']|$))"
    key_value = re.compile(_KEY_VALUE_TEMPLATE.format(skip=skip), re.IGNORECASE)
    rules = [
        ("url_credential", _URL_CREDENTIAL_RE, rf"\g<prefix>{escaped}@"),
        ("bearer", _BEARER_RE, rf"\g<scheme> {escaped}"),
        ("credential", key_value, rf"\g<key>\g<sep>{escaped}"),
        ("api_key", _API_KEY_RE, escaped),
    ]
    if redact_emails:
        rules.append(("email", _EMAIL_RE, escaped))
    return tuple(rules)


def _redact_string(text: str, placeholder: str, redact_emails: bool) -> tuple[str, tuple[str, ...]]:
    kinds: list[str] = []
    for kind, pattern, replacement in _rules(placeholder, redact_emails):
        text, count = pattern.subn(replacement, text)
        if count:
            kinds.append(kind)
    return text, tuple(kinds)


def redact_text(text: str, config: RedactionConfig | None = None) -> tuple[str, tuple[str, ...]]:
    """Redact secrets in free text.

    Returns the redacted text and the kinds of rules that matched, in rule
    order and without duplicates.
    """
    if not isinstance(text, str):
        raise LogRedactError(f"text must be a str, got {type(text).__name__}")
    config = config if config is not None else RedactionConfig()
    return _redact_string(text, config.placeholder, config.redact_emails)


def redact_record(record: Mapping[str, Any], config: RedactionConfig | None = None) -> RedactionResult:
    """Return a redacted deep copy of ``record`` and the redactions applied."""
    if not isinstance(record, Mapping):
        raise LogRedactError(f"record must be a JSON object, got {type(record).__name__}")
    config = config if config is not None else RedactionConfig()
    redactions: list[Redaction] = []
    redacted = _redact_value(record, "", 1, config, redactions)
    return RedactionResult(record=redacted, redactions=tuple(redactions))


def redact_json_line(line: str, config: RedactionConfig | None = None) -> str:
    """Redact a single JSON log line and return canonical compact JSON.

    The line must hold exactly one JSON object with no duplicate keys, no
    ``NaN``/``Infinity`` constants and no embedded line breaks.
    """
    if not isinstance(line, str):
        raise LogRedactError(f"line must be a str, got {type(line).__name__}")
    if "\n" in line or "\r" in line:
        raise LogRedactError("line must not contain line breaks")
    if not line.strip():
        raise LogRedactError("line is empty")
    try:
        record = json.loads(line, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        raise LogRedactError(f"malformed JSON: {exc.msg} at column {exc.colno}") from exc
    result = redact_record(record, config)
    return json.dumps(result.record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _redact_value(
    value: Any, path: str, depth: int, config: RedactionConfig, redactions: list[Redaction]
) -> Any:
    if isinstance(value, Mapping):
        _check_depth(depth, path, config)
        out: dict[str, Any] = {}
        for key in _sorted_keys(value, path):
            child_path = f"{path}/{_escape_pointer(key)}"
            child = value[key]
            if _normalize_key(key) in config.sensitive_keys:
                _validate_json(child, child_path, depth + 1, config)
                out[key] = config.placeholder
                redactions.append(Redaction(child_path, "key"))
            else:
                out[key] = _redact_value(child, child_path, depth + 1, config, redactions)
        return out
    if isinstance(value, list):
        _check_depth(depth, path, config)
        return [
            _redact_value(item, f"{path}/{index}", depth + 1, config, redactions)
            for index, item in enumerate(value)
        ]
    if isinstance(value, str):
        text, kinds = redact_text(value, config)
        redactions.extend(Redaction(path, kind) for kind in kinds)
        return text
    _check_scalar(value, path)
    return value


def _validate_json(value: Any, path: str, depth: int, config: RedactionConfig) -> None:
    """Validate a subtree that is redacted wholesale, so malformed data never passes."""
    if isinstance(value, Mapping):
        _check_depth(depth, path, config)
        for key in _sorted_keys(value, path):
            _validate_json(value[key], f"{path}/{_escape_pointer(key)}", depth + 1, config)
    elif isinstance(value, list):
        _check_depth(depth, path, config)
        for index, item in enumerate(value):
            _validate_json(item, f"{path}/{index}", depth + 1, config)
    elif not isinstance(value, str):
        _check_scalar(value, path)


def _check_depth(depth: int, path: str, config: RedactionConfig) -> None:
    if depth > config.max_depth:
        raise LogRedactError(f"record nesting exceeds max_depth {config.max_depth} at {path or '/'}")


def _check_scalar(value: Any, path: str) -> None:
    if value is None or isinstance(value, (bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise LogRedactError(f"non-finite number at {path}")
        return
    raise LogRedactError(f"unsupported value type {type(value).__name__} at {path}")


def _sorted_keys(mapping: Mapping[Any, Any], path: str) -> list[str]:
    for key in mapping:
        if not isinstance(key, str):
            raise LogRedactError(f"object key {key!r} at {path or '/'} is not a string")
    return sorted(mapping)


def _normalize_key(key: str) -> str:
    return key.strip().lower().replace("-", "_")


def _escape_pointer(key: str) -> str:
    return key.replace("~", "~0").replace("/", "~1")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise LogRedactError(f"duplicate key {key!r}")
        out[key] = value
    return out


def _reject_constant(name: str) -> Any:
    raise LogRedactError(f"non-finite number {name} is not allowed")
