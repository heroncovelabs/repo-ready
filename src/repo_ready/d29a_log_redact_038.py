"""Redact secrets from structured JSON log records (variant d29a-038).

``redact_record`` walks a JSON-compatible log record and returns a redacted
copy together with a report of what was removed:

- values under sensitive keys (``password``, ``authorization``, ...) are
  replaced wholesale, whatever their type;
- inside every other string, bearer tokens, well-known API key formats,
  ``key=value`` credentials, credentials embedded in URLs and email addresses
  are replaced with the policy placeholder.

Mapping keys are visited in sorted order and the output is rebuilt with sorted
keys, so the same input always yields an identical ``RedactionResult``.
``redact_json_line`` applies the same rules to a single JSON log line.
Malformed input raises ``LogRedactError`` whose message never echoes the
offending value.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass

JsonValue = None | bool | int | float | str | list["JsonValue"] | dict[str, "JsonValue"]

KIND_SENSITIVE_KEY = "sensitive_key"
KIND_URL_CREDENTIAL = "url_credential"
KIND_BEARER = "bearer_token"
KIND_API_KEY = "api_key"
KIND_ASSIGNMENT = "credential_assignment"
KIND_EMAIL = "email"

DEFAULT_PLACEHOLDER = "[REDACTED]"
DEFAULT_MAX_DEPTH = 32
MAX_DEPTH_LIMIT = 256
MAX_PLACEHOLDER_LENGTH = 64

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

_KEY_NAME = re.compile(r"[a-z0-9][a-z0-9_.]{0,63}")
_PLACEHOLDER = re.compile(r"[\x20-\x7e]{1,%d}" % MAX_PLACEHOLDER_LENGTH)

# Applied in order: URL credentials first so ``user:pass@host`` is not
# mistaken for an email address, assignments before API keys so the key name
# survives, and emails last.
_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (KIND_URL_CREDENTIAL, re.compile(r"\b([a-z][a-z0-9+.-]*://)[^\s/:@]+:[^\s/@]+(?=@)", re.I)),
    (KIND_BEARER, re.compile(r"\b(Bearer\s+)[A-Za-z0-9\-._~+/]+=*", re.I)),
    (
        KIND_ASSIGNMENT,
        re.compile(
            r"\b((?:api[_-]?key|access[_-]?token|token|secret|password|passwd|pwd)\s*[=:]\s*)"
            r"[^\s&,;\"']+",
            re.I,
        ),
    ),
    (
        KIND_API_KEY,
        re.compile(
            r"\b(?:AKIA[0-9A-Z]{16}"
            r"|gh[pousr]_[A-Za-z0-9]{36,}"
            r"|(?:sk|pk|rk)_(?:live|test)_[A-Za-z0-9]{16,}"
            r"|xox[abprs]-[A-Za-z0-9-]{10,})\b"
        ),
    ),
    (KIND_EMAIL, re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b")),
)


class LogRedactError(ValueError):
    """Raised when a record, line or policy is malformed."""


@dataclass(frozen=True)
class RedactionPolicy:
    """How records are redacted.

    ``sensitive_keys`` are matched case-insensitively with ``-`` treated as
    ``_``; ``max_depth`` bounds nesting of objects and arrays (the record
    itself is depth 1).
    """

    placeholder: str = DEFAULT_PLACEHOLDER
    sensitive_keys: tuple[str, ...] = DEFAULT_SENSITIVE_KEYS
    max_depth: int = DEFAULT_MAX_DEPTH

    def __post_init__(self) -> None:
        if not isinstance(self.placeholder, str) or not _PLACEHOLDER.fullmatch(self.placeholder):
            raise LogRedactError(
                f"placeholder must be 1-{MAX_PLACEHOLDER_LENGTH} printable ASCII characters"
            )
        if not isinstance(self.sensitive_keys, tuple):
            raise LogRedactError("sensitive_keys must be a tuple of strings")
        normalized = []
        for key in self.sensitive_keys:
            if not isinstance(key, str) or not _KEY_NAME.fullmatch(_normalize_key(key)):
                raise LogRedactError("sensitive_keys entries must be simple key names")
            normalized.append(_normalize_key(key))
        if len(set(normalized)) != len(normalized):
            raise LogRedactError("sensitive_keys must not contain duplicates")
        object.__setattr__(self, "sensitive_keys", tuple(sorted(normalized)))
        if (
            isinstance(self.max_depth, bool)
            or not isinstance(self.max_depth, int)
            or not 1 <= self.max_depth <= MAX_DEPTH_LIMIT
        ):
            raise LogRedactError(f"max_depth must be an integer between 1 and {MAX_DEPTH_LIMIT}")


@dataclass(frozen=True, order=True)
class Redaction:
    """``count`` matches of one ``kind`` removed at one JSON ``path``."""

    path: str
    kind: str
    count: int


@dataclass(frozen=True)
class RedactionResult:
    """The redacted record and its redactions sorted by path, then kind."""

    record: dict[str, JsonValue]
    redactions: tuple[Redaction, ...] = ()

    @property
    def redacted(self) -> bool:
        return bool(self.redactions)

    @property
    def total(self) -> int:
        return sum(item.count for item in self.redactions)


def redact_text(text: str, policy: RedactionPolicy | None = None) -> str:
    """Return ``text`` with every secret pattern replaced by the placeholder."""
    if not isinstance(text, str):
        raise LogRedactError("text must be a string")
    redacted, _ = _redact_string(text, policy or RedactionPolicy())
    return redacted


def redact_record(
    record: Mapping[str, JsonValue], policy: RedactionPolicy | None = None
) -> RedactionResult:
    """Return a redacted copy of a JSON log ``record`` and what was removed."""
    if not isinstance(record, Mapping):
        raise LogRedactError("record must be a JSON object")
    policy = policy or RedactionPolicy()
    found: list[Redaction] = []
    redacted = _redact_value(record, "$", 1, policy, frozenset(policy.sensitive_keys), found)
    return RedactionResult(redacted, tuple(sorted(found)))  # type: ignore[arg-type]


def redact_json_line(line: str, policy: RedactionPolicy | None = None) -> str:
    """Redact one JSON log line and re-serialize it with sorted keys."""
    if not isinstance(line, str):
        raise LogRedactError("line must be a string")
    if not line.strip():
        raise LogRedactError("line must not be empty")
    if "\n" in line or "\r" in line:
        raise LogRedactError("line must be a single line without line breaks")
    try:
        record = json.loads(
            line, object_pairs_hook=_unique_object, parse_constant=_reject_constant
        )
    except LogRedactError:
        raise
    except (ValueError, RecursionError) as exc:
        # ValueError covers JSONDecodeError and over-long integer literals.
        raise LogRedactError("line is not valid JSON") from exc
    if not isinstance(record, dict):
        raise LogRedactError("line must hold a JSON object")
    result = redact_record(record, policy)
    return json.dumps(result.record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _normalize_key(key: str) -> str:
    return key.lower().replace("-", "_")


def _unique_object(pairs: list[tuple[str, JsonValue]]) -> dict[str, JsonValue]:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise LogRedactError("line contains duplicate object keys")
    return obj


def _reject_constant(name: str) -> None:
    raise LogRedactError(f"line contains non-finite number {name}")


def _redact_string(text: str, policy: RedactionPolicy) -> tuple[str, list[tuple[str, int]]]:
    counts: list[tuple[str, int]] = []

    def replace(match: re.Match[str]) -> str:
        # Group 1, when present, is a prefix such as ``Bearer `` that is kept.
        return (match.group(1) if match.re.groups else "") + policy.placeholder

    for kind, pattern in _PATTERNS:
        text, count = pattern.subn(replace, text)
        if count:
            counts.append((kind, count))
    return text, counts


def _redact_value(
    value: object,
    path: str,
    depth: int,
    policy: RedactionPolicy,
    sensitive: frozenset[str],
    found: list[Redaction],
) -> JsonValue:
    if value is None or isinstance(value, (bool, int)):
        return value  # type: ignore[return-value]
    if isinstance(value, float):
        if not math.isfinite(value):
            raise LogRedactError(f"non-finite number at {path}")
        return value
    if isinstance(value, str):
        redacted, counts = _redact_string(value, policy)
        found.extend(Redaction(path, kind, count) for kind, count in counts)
        return redacted
    if depth > policy.max_depth:
        raise LogRedactError(f"nesting deeper than {policy.max_depth} at {path}")
    if isinstance(value, list):
        return [
            _redact_value(item, f"{path}[{index}]", depth + 1, policy, sensitive, found)
            for index, item in enumerate(value)
        ]
    if isinstance(value, Mapping):
        if not all(isinstance(key, str) for key in value):
            raise LogRedactError(f"object keys must be strings at {path}")
        out: dict[str, JsonValue] = {}
        for key in sorted(value):
            child = f"{path}.{key}"
            if _normalize_key(key) in sensitive:
                out[key] = policy.placeholder
                found.append(Redaction(child, KIND_SENSITIVE_KEY, 1))
            else:
                out[key] = _redact_value(value[key], child, depth + 1, policy, sensitive, found)
        return out
    raise LogRedactError(f"unsupported value type {type(value).__name__} at {path}")
