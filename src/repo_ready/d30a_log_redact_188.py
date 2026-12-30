"""Redact secrets from structured JSON log records (variant d30a-188).

``redact_record(record)`` walks a JSON-compatible log record and returns a
``RedactionResult`` holding a redacted deep copy plus one ``Redaction`` per
(path, kind) that fired:

- values stored under secret-named keys (``password``, ``api_key``,
  ``Authorization``, ...) are replaced wholesale, whatever their type;
- inside every other string, bearer tokens, credentials embedded in URLs,
  ``key=value`` credential assignments, well-known API key shapes and email
  addresses are replaced in place.

``redact_json_line(line)`` does the same for a single JSON log line and emits
canonical JSON (sorted keys, compact separators). Input is validated strictly:
only ``dict``/``list``/``str``/``int``/``float``/``bool``/``None`` are accepted,
keys must be strings, floats must be finite and nesting is bounded. Only the
Python standard library is used and results are fully deterministic.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

__all__ = [
    "DEFAULT_PLACEHOLDER",
    "DEFAULT_SENSITIVE_KEYS",
    "LogRedactError",
    "Redaction",
    "RedactionConfig",
    "RedactionResult",
    "redact_json_line",
    "redact_record",
]

DEFAULT_PLACEHOLDER = "[REDACTED]"

# Compacted (lower-cased, alphanumeric-only) key names whose values are always redacted.
DEFAULT_SENSITIVE_KEYS: tuple[str, ...] = (
    "accesstoken",
    "apikey",
    "authorization",
    "clientsecret",
    "cookie",
    "passwd",
    "password",
    "privatekey",
    "refreshtoken",
    "secret",
    "setcookie",
    "token",
)

MAX_DEPTH_LIMIT = 1000

_KEY_NAME = re.compile(r"[A-Za-z0-9_.-]*[A-Za-z0-9][A-Za-z0-9_.-]*")
_PLACEHOLDER = re.compile(r"[^\x00-\x1f\x7f]+")

_URL_CREDENTIALS = re.compile(r"(?P<prefix>\b[a-z][a-z0-9+.-]*://)[^\s/:@]+:[^\s/@]+(?=@)", re.IGNORECASE)
_BEARER = re.compile(r"\b(?P<prefix>bearer\s+)[A-Za-z0-9._~+/-]+=*", re.IGNORECASE)
_ASSIGNMENT = re.compile(
    r"\b(?P<prefix>(?:access[_-]?token|api[_-]?key|client[_-]?secret|passwd|password|pwd|secret|token)\s*[=:]\s*)"
    r"[^\s&,;\"']+",
    re.IGNORECASE,
)
_API_KEY = re.compile(
    r"\b(?:(?:AKIA|ASIA)[0-9A-Z]{16}"
    r"|gh[oprsu]_[A-Za-z0-9]{36,}"
    r"|xox[abposr]-[A-Za-z0-9-]{10,}"
    r"|sk-[A-Za-z0-9]{20,}"
    r"|[sr]k_(?:live|test)_[A-Za-z0-9]{16,})\b"
)
_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b")

# (kind, pattern) applied in this order; a pattern with a ``prefix`` group keeps that prefix.
_STRING_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("url-credentials", _URL_CREDENTIALS),
    ("bearer-token", _BEARER),
    ("credential-assignment", _ASSIGNMENT),
    ("api-key", _API_KEY),
    ("email", _EMAIL),
)

SENSITIVE_KEY_KIND = "sensitive-key"


class LogRedactError(ValueError):
    """Raised when a record, line or configuration is malformed."""


@dataclass(frozen=True)
class Redaction:
    """One kind of redaction applied ``count`` times at JSON pointer ``path``."""

    path: str
    kind: str
    count: int


@dataclass(frozen=True)
class RedactionConfig:
    """Redaction settings; ``sensitive_keys`` are compared after compacting key names."""

    placeholder: str = DEFAULT_PLACEHOLDER
    sensitive_keys: tuple[str, ...] = DEFAULT_SENSITIVE_KEYS
    max_depth: int = 32

    def __post_init__(self) -> None:
        if not isinstance(self.placeholder, str) or not _PLACEHOLDER.fullmatch(self.placeholder):
            raise LogRedactError("placeholder must be a non-empty string without control characters")
        if not isinstance(self.sensitive_keys, tuple):
            raise LogRedactError("sensitive_keys must be a tuple of strings")
        for key in self.sensitive_keys:
            if not isinstance(key, str) or not _KEY_NAME.fullmatch(key):
                raise LogRedactError(f"invalid sensitive key: {key!r}")
        if isinstance(self.max_depth, bool) or not isinstance(self.max_depth, int):
            raise LogRedactError("max_depth must be an integer")
        if not 1 <= self.max_depth <= MAX_DEPTH_LIMIT:
            raise LogRedactError(f"max_depth must be between 1 and {MAX_DEPTH_LIMIT}")


@dataclass(frozen=True)
class RedactionResult:
    """A redacted deep copy of a record and the redactions sorted by path and kind."""

    record: dict[str, object]
    redactions: tuple[Redaction, ...] = field(default=())

    @property
    def total(self) -> int:
        return sum(item.count for item in self.redactions)


def redact_record(record: Mapping[str, object], config: RedactionConfig | None = None) -> RedactionResult:
    """Return a redacted deep copy of ``record`` with keys in sorted order."""
    config = _resolve_config(config)
    if not isinstance(record, Mapping):
        raise LogRedactError("record must be a mapping")
    _validate(record, "", 1, config.max_depth)
    sensitive = frozenset(_compact(key) for key in config.sensitive_keys)
    found: list[Redaction] = []
    redacted = _redact_value(record, "", config.placeholder, sensitive, found)
    found.sort(key=lambda item: (item.path, item.kind))
    return RedactionResult(record=redacted, redactions=tuple(found))


def redact_json_line(line: str, config: RedactionConfig | None = None) -> str:
    """Redact one JSON log line and return it as canonical single-line JSON."""
    config = _resolve_config(config)
    if not isinstance(line, str):
        raise LogRedactError("line must be a string")
    if not line.strip():
        raise LogRedactError("line must not be empty")
    if "\n" in line or "\r" in line:
        raise LogRedactError("line must not contain line breaks")
    try:
        record = json.loads(line, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        raise LogRedactError(f"invalid JSON: {exc.msg}") from exc
    except RecursionError as exc:
        raise LogRedactError("record is nested too deeply") from exc
    if not isinstance(record, dict):
        raise LogRedactError("log line must hold a JSON object")
    result = redact_record(record, config)
    return json.dumps(result.record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _resolve_config(config: RedactionConfig | None) -> RedactionConfig:
    if config is None:
        return RedactionConfig()
    if not isinstance(config, RedactionConfig):
        raise LogRedactError("config must be a RedactionConfig")
    return config


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise LogRedactError(f"duplicate key: {key!r}")
        result[key] = value
    return result


def _reject_constant(name: str) -> object:
    raise LogRedactError(f"non-finite number not allowed: {name}")


def _compact(key: str) -> str:
    return "".join(char for char in key.lower() if char.isalnum())


def _pointer(parent: str, token: str | int) -> str:
    return parent + "/" + str(token).replace("~", "~0").replace("/", "~1")


def _validate(value: object, path: str, depth: int, max_depth: int) -> None:
    if isinstance(value, Mapping | list):
        if depth > max_depth:
            raise LogRedactError(f"nesting deeper than {max_depth} at {path or '/'}")
        if isinstance(value, Mapping):
            for key, child in value.items():
                if not isinstance(key, str):
                    raise LogRedactError(f"non-string key {key!r} at {path or '/'}")
                _validate(child, _pointer(path, key), depth + 1, max_depth)
        else:
            for index, child in enumerate(value):
                _validate(child, _pointer(path, index), depth + 1, max_depth)
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise LogRedactError(f"non-finite number at {path or '/'}")
    elif value is not None and not isinstance(value, str | int):
        raise LogRedactError(f"unsupported value of type {type(value).__name__} at {path or '/'}")


def _redact_value(
    value: object, path: str, placeholder: str, sensitive: frozenset[str], found: list[Redaction]
) -> object:
    if isinstance(value, Mapping):
        result: dict[str, object] = {}
        for key in sorted(value):
            child_path = _pointer(path, key)
            if _compact(key) in sensitive:
                result[key] = placeholder
                found.append(Redaction(child_path, SENSITIVE_KEY_KIND, 1))
            else:
                result[key] = _redact_value(value[key], child_path, placeholder, sensitive, found)
        return result
    if isinstance(value, list):
        return [
            _redact_value(child, _pointer(path, index), placeholder, sensitive, found)
            for index, child in enumerate(value)
        ]
    if isinstance(value, str):
        return _redact_string(value, path, placeholder, found)
    return value


def _redact_string(text: str, path: str, placeholder: str, found: list[Redaction]) -> str:
    for kind, pattern in _STRING_RULES:
        text, count = pattern.subn(_replacer(pattern, placeholder), text)
        if count:
            found.append(Redaction(path, kind, count))
    return text


def _replacer(pattern: re.Pattern[str], placeholder: str) -> Callable[[re.Match[str]], str]:
    if "prefix" in pattern.groupindex:
        return lambda match: match.group("prefix") + placeholder
    return lambda match: placeholder
