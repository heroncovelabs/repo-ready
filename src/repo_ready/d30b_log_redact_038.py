"""Redact secrets from structured JSON log records (variant d30b-038).

``redact_record`` walks a JSON-compatible ``dict`` and returns a redacted copy
plus a report of what was masked:

- values stored under a sensitive key (``password``, ``api_key``,
  ``authorization`` ...) are replaced wholesale, whatever their type;
- inside every other string, URL credentials (``scheme://user:pass@``),
  bearer tokens, well-known API key formats, ``key=value`` credential
  assignments, and email addresses are masked, in that fixed order.

Output dicts have sorted keys and redactions are reported in traversal order,
so the same input always yields an identical ``RedactionResult``.  Masking is
idempotent: redacting an already redacted record reports nothing new.

``redact_json_line`` applies the same rules to one serialized JSON object and
returns canonical compact JSON.  Malformed input raises ``LogRedactError``
whose message names only the offending location, never the value itself.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

DEFAULT_MASK = "[REDACTED]"
DEFAULT_SENSITIVE_KEYS = (
    "access_token",
    "api_key",
    "apikey",
    "authorization",
    "client_secret",
    "cookie",
    "passwd",
    "password",
    "private_key",
    "refresh_token",
    "secret",
    "set_cookie",
    "token",
)
DEFAULT_MAX_DEPTH = 32
MAX_DEPTH_LIMIT = 256
KINDS = ("key", "url_credential", "bearer", "api_key", "credential", "email")

PathSegment = str | int

_MASK_RE = re.compile(r"[!-?A-~]{1,64}")  # printable ASCII without space or "@"
_KEY_RE = re.compile(r"[a-z0-9_]{1,64}")
_URL_CREDENTIAL_RE = re.compile(r"(?<=://)([^\s/:@]+):([^\s/@]+)@")
_BEARER_RE = re.compile(r"\b(Bearer\s+)([A-Za-z0-9\-._~+/]+=*)", re.IGNORECASE)
_API_KEY_RE = re.compile(
    r"\b(?:AKIA[0-9A-Z]{16}"
    r"|gh[pousr]_[A-Za-z0-9]{36}"
    r"|(?:sk|pk|rk)_(?:live|test)_[A-Za-z0-9]{16,}"
    r"|xox[abprs]-[A-Za-z0-9-]{10,})\b"
)
_CREDENTIAL_RE = re.compile(
    r"\b((?:password|passwd|pwd|secret|token|api[_-]?key)\s*[=:]\s*)([^\s,;&\"']+)",
    re.IGNORECASE,
)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b")

# Applied to every string in this order; each callback maps (match, mask) to its replacement.
_TEXT_RULES: tuple[tuple[str, re.Pattern[str], Callable[[re.Match[str], str], str]], ...] = (
    ("url_credential", _URL_CREDENTIAL_RE, lambda m, mask: f"{mask}@"),
    ("bearer", _BEARER_RE, lambda m, mask: m.group(1) + mask),
    ("api_key", _API_KEY_RE, lambda m, mask: mask),
    ("credential", _CREDENTIAL_RE, lambda m, mask: m.group(1) + mask),
    ("email", _EMAIL_RE, lambda m, mask: mask),
)


class LogRedactError(ValueError):
    """Raised when a record, JSON line, or policy is malformed."""


@dataclass(frozen=True)
class RedactionPolicy:
    """Settings controlling what is masked and how deep records may nest.

    ``sensitive_keys`` are matched case-insensitively with ``-`` treated as
    ``_``; they are stored normalized, deduplicated, and sorted.
    """

    mask: str = DEFAULT_MASK
    sensitive_keys: tuple[str, ...] = DEFAULT_SENSITIVE_KEYS
    max_depth: int = DEFAULT_MAX_DEPTH

    def __post_init__(self) -> None:
        if not isinstance(self.mask, str) or not _MASK_RE.fullmatch(self.mask):
            raise LogRedactError("mask must be 1-64 printable ASCII characters without spaces or '@'")
        if not isinstance(self.sensitive_keys, tuple):
            raise LogRedactError("sensitive_keys must be a tuple of strings")
        normalized = set()
        for key in self.sensitive_keys:
            if not isinstance(key, str) or not _KEY_RE.fullmatch(_normalize_key(key)):
                raise LogRedactError("sensitive_keys entries must be 1-64 letters, digits, '_' or '-'")
            normalized.add(_normalize_key(key))
        object.__setattr__(self, "sensitive_keys", tuple(sorted(normalized)))
        if (
            not isinstance(self.max_depth, int)
            or isinstance(self.max_depth, bool)
            or not 1 <= self.max_depth <= MAX_DEPTH_LIMIT
        ):
            raise LogRedactError(f"max_depth must be an integer between 1 and {MAX_DEPTH_LIMIT}")


@dataclass(frozen=True)
class Redaction:
    """``count`` matches of one ``kind`` masked at ``path`` (keys and list indices)."""

    path: tuple[PathSegment, ...]
    kind: str
    count: int


@dataclass(frozen=True)
class RedactionResult:
    """The redacted record and every redaction applied, in traversal order."""

    record: dict[str, Any]
    redactions: tuple[Redaction, ...]

    @property
    def changed(self) -> bool:
        return bool(self.redactions)


def redact_record(record: dict[str, Any], policy: RedactionPolicy | None = None) -> RedactionResult:
    """Return a redacted, key-sorted copy of ``record`` and the redactions made."""
    policy = RedactionPolicy() if policy is None else policy
    if not isinstance(policy, RedactionPolicy):
        raise LogRedactError("policy must be a RedactionPolicy")
    if not isinstance(record, dict):
        raise LogRedactError("record must be a dict")
    _validate(record, (), 1, policy.max_depth)
    redactions: list[Redaction] = []
    redacted = _redact_value(record, (), policy, redactions)
    return RedactionResult(redacted, tuple(redactions))


def redact_json_line(line: str, policy: RedactionPolicy | None = None) -> str:
    """Redact one JSON object given as a single line; return canonical compact JSON."""
    if not isinstance(line, str):
        raise LogRedactError("line must be a string")
    if not line or line != line.strip() or "\n" in line or "\r" in line:
        raise LogRedactError("line must be a single non-empty JSON object without surrounding whitespace")
    try:
        record = json.loads(line, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except (json.JSONDecodeError, RecursionError) as exc:
        raise LogRedactError("line is not valid JSON") from exc
    if not isinstance(record, dict):
        raise LogRedactError("line must contain a JSON object")
    result = redact_record(record, policy)
    return json.dumps(result.record, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _normalize_key(key: str) -> str:
    return key.lower().replace("-", "_")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise LogRedactError("line contains a duplicate object key")
        result[key] = value
    return result


def _reject_constant(name: str) -> None:
    raise LogRedactError("line contains a non-finite number")


def _describe(path: tuple[PathSegment, ...]) -> str:
    return "record" + "".join(f"[{segment!r}]" for segment in path)


def _validate(value: Any, path: tuple[PathSegment, ...], depth: int, max_depth: int) -> None:
    if isinstance(value, (dict, list)) and depth > max_depth:
        raise LogRedactError(f"{_describe(path)} exceeds max_depth {max_depth}")
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise LogRedactError(f"{_describe(path)} has a non-string key")
            _validate(item, path + (key,), depth + 1, max_depth)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _validate(item, path + (index,), depth + 1, max_depth)
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise LogRedactError(f"{_describe(path)} is not a finite number")
    elif value is not None and not isinstance(value, (str, int)):
        raise LogRedactError(f"{_describe(path)} has unsupported type {type(value).__name__}")


def _redact_value(
    value: Any,
    path: tuple[PathSegment, ...],
    policy: RedactionPolicy,
    redactions: list[Redaction],
) -> Any:
    if isinstance(value, dict):
        result: dict[str, Any] = {}
        for key in sorted(value):
            child = path + (key,)
            if _normalize_key(key) in policy.sensitive_keys:
                result[key] = policy.mask
                if value[key] != policy.mask:
                    redactions.append(Redaction(child, "key", 1))
            else:
                result[key] = _redact_value(value[key], child, policy, redactions)
        return result
    if isinstance(value, list):
        return [_redact_value(item, path + (index,), policy, redactions) for index, item in enumerate(value)]
    if isinstance(value, str):
        return _redact_text(value, path, policy.mask, redactions)
    return value


def _redact_text(text: str, path: tuple[PathSegment, ...], mask: str, redactions: list[Redaction]) -> str:
    for kind, pattern, replace in _TEXT_RULES:
        count = 0

        def substitute(match: re.Match[str]) -> str:
            nonlocal count
            replacement = replace(match, mask)
            if replacement != match.group(0):  # already-masked matches are not recounted
                count += 1
            return replacement

        text = pattern.sub(substitute, text)
        if count:
            redactions.append(Redaction(path, kind, count))
    return text
