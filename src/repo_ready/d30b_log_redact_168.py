"""Deterministic redaction of secrets from structured JSON log records (variant d30b-168).

Values under sensitive keys (``password``, ``api_key``, ``Authorization``...) are
replaced wholesale. Every other string value is scanned for bearer tokens,
well-known API key formats, ``key=value`` credential assignments, credentials
embedded in URLs and email addresses. Output dictionaries are rebuilt with
sorted keys and findings are sorted, so the same input always yields the same
output. Only the standard library is used.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "DEFAULT_PLACEHOLDER",
    "DEFAULT_SENSITIVE_KEYS",
    "MAX_DEPTH_LIMIT",
    "Finding",
    "RedactionConfig",
    "RedactionError",
    "RedactionResult",
    "redact_json_line",
    "redact_record",
    "redact_text",
]

DEFAULT_PLACEHOLDER = "[REDACTED]"
DEFAULT_SENSITIVE_KEYS: tuple[str, ...] = (
    "access_token",
    "api_key",
    "authorization",
    "client_secret",
    "cookie",
    "passwd",
    "password",
    "private_key",
    "refresh_token",
    "secret",
    "session_id",
    "token",
)
MAX_DEPTH_LIMIT = 256

_PLACEHOLDER_RE = re.compile(r"[\x21-\x7e](?:[\x20-\x7e]{0,62}[\x21-\x7e])?")
_KEY_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
_IDENTIFIER_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

# One combined pattern, applied in a single left-to-right pass, so replaced text
# is never rescanned. Each alternative's prefix group holds text kept verbatim.
_SECRET_RE = re.compile(
    r"(?P<url_credentials>\b[A-Za-z][A-Za-z0-9+.-]*://)[^\s/@:]+:[^\s/@]+@"
    r"|(?P<bearer_token>\b(?i:bearer)\s+)[A-Za-z0-9._~+/-]{8,}=*"
    r"|(?P<credential_assignment>\b(?i:api[_-]?key|access[_-]?token|auth[_-]?token"
    r"|client[_-]?secret|secret|password|passwd|pwd|token)[\"']?\s*[=:]\s*[\"']?)"
    r"[^\s\"',;&]+"
    r"|(?P<api_key>)\b(?:AKIA[0-9A-Z]{16}|sk-[A-Za-z0-9_-]{20,}"
    r"|gh[pousr]_[A-Za-z0-9]{36,}|xox[abprs]-[A-Za-z0-9-]{10,})\b"
    r"|(?P<email>)[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b"
)


class RedactionError(ValueError):
    """Raised for invalid configuration, malformed records or malformed JSON lines."""


def _normalize_key(key: str) -> str:
    return re.sub(r"[_.-]", "", key).lower()


@dataclass(frozen=True)
class RedactionConfig:
    """Redaction settings. ``sensitive_keys`` match case-insensitively, ignoring ``_ - .``."""

    placeholder: str = DEFAULT_PLACEHOLDER
    sensitive_keys: tuple[str, ...] = DEFAULT_SENSITIVE_KEYS
    max_depth: int = 32
    _normalized_keys: frozenset[str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.placeholder, str) or not _PLACEHOLDER_RE.fullmatch(self.placeholder):
            raise RedactionError("placeholder must be 1-64 printable ASCII characters without edge spaces")
        if _SECRET_RE.search(self.placeholder):
            raise RedactionError("placeholder must not itself look like a secret")
        if not isinstance(self.sensitive_keys, tuple):
            raise RedactionError("sensitive_keys must be a tuple of strings")
        for key in self.sensitive_keys:
            if not isinstance(key, str) or not _KEY_NAME_RE.fullmatch(key):
                raise RedactionError(f"invalid sensitive key: {key!r}")
        if isinstance(self.max_depth, bool) or not isinstance(self.max_depth, int):
            raise RedactionError("max_depth must be an integer")
        if not 1 <= self.max_depth <= MAX_DEPTH_LIMIT:
            raise RedactionError(f"max_depth must be between 1 and {MAX_DEPTH_LIMIT}")
        normalized = frozenset(_normalize_key(key) for key in self.sensitive_keys)
        object.__setattr__(self, "_normalized_keys", normalized)

    def is_sensitive_key(self, key: str) -> bool:
        return _normalize_key(key) in self._normalized_keys


@dataclass(frozen=True, order=True)
class Finding:
    """One redaction: the JSON path of the value and the kind of secret found."""

    path: str
    kind: str


@dataclass(frozen=True)
class RedactionResult:
    """Redacted copy of a record plus its findings, sorted by ``(path, kind)``."""

    record: dict[str, Any]
    findings: tuple[Finding, ...]

    @property
    def redacted(self) -> bool:
        return bool(self.findings)


def _resolve_config(config: RedactionConfig | None) -> RedactionConfig:
    if config is None:
        return RedactionConfig()
    if not isinstance(config, RedactionConfig):
        raise RedactionError("config must be a RedactionConfig")
    return config


def _scan_text(text: str, placeholder: str) -> tuple[str, list[str]]:
    kinds: list[str] = []

    def replace(match: re.Match[str]) -> str:
        kind = match.lastgroup
        assert kind is not None
        if match.group(0)[len(match.group(kind)) :] == placeholder:
            return match.group(0)  # already redacted; keeps redaction idempotent
        kinds.append(kind)
        return match.group(kind) + placeholder + ("@" if kind == "url_credentials" else "")

    return _SECRET_RE.sub(replace, text), kinds


def redact_text(text: str, config: RedactionConfig | None = None) -> tuple[str, tuple[str, ...]]:
    """Redact secrets in ``text``; return the new text and the kinds found, in order."""
    if not isinstance(text, str):
        raise RedactionError("text must be a string")
    redacted, kinds = _scan_text(text, _resolve_config(config).placeholder)
    return redacted, tuple(kinds)


def _child_path(path: str, key: str) -> str:
    if _IDENTIFIER_RE.fullmatch(key):
        return f"{path}.{key}"
    return f"{path}[{json.dumps(key, ensure_ascii=False)}]"


def _redact_value(value: Any, path: str, depth: int, config: RedactionConfig, findings: list[Finding]) -> Any:
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise RedactionError(f"non-finite number at {path}")
        return value
    if isinstance(value, str):
        redacted, kinds = _scan_text(value, config.placeholder)
        findings.extend(Finding(path, kind) for kind in kinds)
        return redacted
    if isinstance(value, (dict, list)):
        if depth >= config.max_depth:
            raise RedactionError(f"nesting deeper than max_depth={config.max_depth} at {path}")
        if isinstance(value, list):
            return [
                _redact_value(item, f"{path}[{index}]", depth + 1, config, findings)
                for index, item in enumerate(value)
            ]
        return _redact_mapping(value, path, depth + 1, config, findings)
    raise RedactionError(f"unsupported value type {type(value).__name__} at {path}")


def _redact_mapping(
    mapping: dict[Any, Any], path: str, depth: int, config: RedactionConfig, findings: list[Finding]
) -> dict[str, Any]:
    for key in mapping:
        if not isinstance(key, str):
            raise RedactionError(f"non-string key {key!r} at {path}")
    result: dict[str, Any] = {}
    for key in sorted(mapping):
        child = _child_path(path, key)
        if config.is_sensitive_key(key):
            findings.append(Finding(child, "sensitive_key"))
            result[key] = config.placeholder
        else:
            result[key] = _redact_value(mapping[key], child, depth, config, findings)
    return result


def redact_record(record: dict[str, Any], config: RedactionConfig | None = None) -> RedactionResult:
    """Return a redacted deep copy of a JSON-compatible log record; the input is not modified."""
    config = _resolve_config(config)
    if not isinstance(record, dict):
        raise RedactionError("record must be a dict")
    findings: list[Finding] = []
    redacted = _redact_mapping(record, "$", 1, config, findings)
    return RedactionResult(record=redacted, findings=tuple(sorted(findings)))


def _reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise RedactionError(f"duplicate key {key!r}")
        result[key] = value
    return result


def _reject_constant(name: str) -> Any:
    raise RedactionError(f"non-finite number {name} is not valid JSON")


def redact_json_line(line: str, config: RedactionConfig | None = None) -> str:
    """Redact one JSON-object log line; return compact JSON with sorted keys.

    The line must hold exactly one object and no line breaks (a trailing
    newline is rejected). Duplicate keys and ``NaN``/``Infinity`` are refused.
    """
    config = _resolve_config(config)
    if not isinstance(line, str):
        raise RedactionError("line must be a string")
    if not line.strip():
        raise RedactionError("line is empty")
    if "\n" in line or "\r" in line:
        raise RedactionError("line must not contain line breaks")
    try:
        record = json.loads(line, object_pairs_hook=_reject_duplicates, parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        raise RedactionError(f"malformed JSON: {exc.msg}") from exc
    except RecursionError as exc:
        raise RedactionError("JSON nesting is too deep") from exc
    if not isinstance(record, dict):
        raise RedactionError("log line must be a JSON object")
    result = redact_record(record, config)
    return json.dumps(result.record, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
