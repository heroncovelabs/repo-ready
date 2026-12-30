"""Redact credentials from structured JSON log records (variant d30b-088).

``redact_record(record, config)`` returns a redacted deep copy of one JSON
log record together with a sorted list of what was redacted.
``redact_json_line(line, config)`` does the same for a single serialized
record and returns canonical JSON (sorted keys, compact separators), so the
output depends only on the arguments.  Only the standard library is used and
the input is never mutated.

Two kinds of redaction are applied:

* The whole value of a key listed in ``RedactionConfig.sensitive_keys`` is
  replaced by the mask, whatever its type.  Keys are compared
  case-insensitively with ``-`` treated as ``_``.
* Every other string value is scanned with a fixed, ordered set of rules:
  bearer tokens, credentials embedded in URLs, ``key=value`` credentials,
  AWS access key ids, GitHub tokens, Slack tokens, ``sk-`` secret keys, JWTs
  and email addresses.  Matches are replaced by the mask; dictionary keys are
  never rewritten.

Each redaction is reported as a :class:`Redaction` holding a JSON Pointer
(RFC 6901) to the value and the rule name.  Redactions are unique and sorted
by ``(path, rule)``.

Errors
------
:class:`LogRedactError` (a ``ValueError``) for a record that is not a JSON
object, a non-string key, a value that is not JSON (tuples, sets, NaN,
infinities, other objects), nesting deeper than ``max_depth``, a JSON line
that is empty, spans lines, does not parse, repeats a key or is not an
object, and for an invalid configuration.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "DEFAULT_MASK",
    "DEFAULT_SENSITIVE_KEYS",
    "MAX_DEPTH_LIMIT",
    "RULE_NAMES",
    "SENSITIVE_KEY_RULE",
    "LogRedactError",
    "Redaction",
    "RedactionConfig",
    "RedactionResult",
    "redact_json_line",
    "redact_record",
]

DEFAULT_MASK = "[REDACTED]"
DEFAULT_SENSITIVE_KEYS: tuple[str, ...] = (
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
    "x_api_key",
)
MAX_DEPTH_LIMIT = 256

_MASK_RE = re.compile(r"[!-~]{1,64}")
_KEY_VALUE_NAMES = (
    r"password|passwd|pwd|secret|client[_-]?secret|token|access[_-]?token"
    r"|refresh[_-]?token|api[_-]?key"
)

# (rule name, pattern, replacement builder); applied in this order.
_Replacer = Callable[[re.Match[str], str], str]
_RULES: tuple[tuple[str, re.Pattern[str], _Replacer], ...] = (
    (
        "bearer_token",
        re.compile(r"\b(bearer)(\s+)[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE),
        lambda m, mask: m.group(1) + m.group(2) + mask,
    ),
    (
        "url_credentials",
        re.compile(r"\b([A-Za-z][A-Za-z0-9+.-]*://)[^\s/@:]+:[^\s/@]+@"),
        lambda m, mask: m.group(1) + mask + "@",
    ),
    (
        "key_value",
        re.compile(
            rf"\b({_KEY_VALUE_NAMES})(\s*[:=]\s*)(\"?)[^\s,;&\"']+",
            re.IGNORECASE,
        ),
        lambda m, mask: m.group(1) + m.group(2) + m.group(3) + mask,
    ),
    (
        "aws_access_key",
        re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
        lambda m, mask: mask,
    ),
    (
        "github_token",
        re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{22,})\b"),
        lambda m, mask: mask,
    ),
    (
        "slack_token",
        re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,}"),
        lambda m, mask: mask,
    ),
    (
        "secret_key",
        re.compile(r"\bsk-[A-Za-z0-9_-]{20,}"),
        lambda m, mask: mask,
    ),
    (
        "jwt",
        re.compile(r"\beyJ[A-Za-z0-9_-]+\.eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+"),
        lambda m, mask: mask,
    ),
    (
        "email",
        re.compile(
            r"(?<![\w.%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b"
        ),
        lambda m, mask: mask,
    ),
)
SENSITIVE_KEY_RULE = "sensitive_key"
RULE_NAMES: tuple[str, ...] = (SENSITIVE_KEY_RULE,) + tuple(name for name, _, _ in _RULES)


class LogRedactError(ValueError):
    """Raised for a malformed record, JSON line or configuration."""


@dataclass(frozen=True)
class Redaction:
    """One redacted value: a JSON Pointer to it and the rule that fired."""

    path: str
    rule: str

    def to_dict(self) -> dict[str, str]:
        return {"path": self.path, "rule": self.rule}


@dataclass(frozen=True)
class RedactionConfig:
    """Mask text, sensitive key names and maximum nesting depth.

    ``sensitive_keys`` is normalized (lower case, ``-`` as ``_``), deduplicated
    and sorted, so equal configurations compare equal.
    """

    mask: str = DEFAULT_MASK
    sensitive_keys: tuple[str, ...] = DEFAULT_SENSITIVE_KEYS
    max_depth: int = 32

    def __post_init__(self) -> None:
        if not isinstance(self.mask, str) or not _MASK_RE.fullmatch(self.mask):
            raise LogRedactError("mask must be 1-64 printable ASCII characters without whitespace")
        object.__setattr__(self, "sensitive_keys", _normalize_keys(self.sensitive_keys))
        if (
            isinstance(self.max_depth, bool)
            or not isinstance(self.max_depth, int)
            or not 1 <= self.max_depth <= MAX_DEPTH_LIMIT
        ):
            raise LogRedactError(f"max_depth must be an integer from 1 to {MAX_DEPTH_LIMIT}")


@dataclass(frozen=True)
class RedactionResult:
    """A redacted copy of a record and the sorted redactions applied to it."""

    record: dict[str, Any]
    redactions: tuple[Redaction, ...] = ()

    @property
    def changed(self) -> bool:
        return bool(self.redactions)


def redact_record(record: Mapping[str, Any], config: RedactionConfig | None = None) -> RedactionResult:
    """Return a redacted deep copy of ``record`` and what was redacted.

    Raises:
        LogRedactError: ``record`` is not a JSON object, holds a non-JSON value
            or non-string key, or nests deeper than ``config.max_depth``.
    """
    config = _check_config(config)
    if not isinstance(record, Mapping):
        raise LogRedactError(f"record must be a mapping, got {type(record).__name__}")
    _validate(record, depth=1, path="", max_depth=config.max_depth)
    found: set[Redaction] = set()
    redacted = _redact(record, "", config, found)
    return RedactionResult(record=redacted, redactions=tuple(sorted(found, key=lambda r: (r.path, r.rule))))


def redact_json_line(line: str, config: RedactionConfig | None = None) -> str:
    """Redact one serialized JSON log record and return canonical JSON.

    Raises:
        LogRedactError: ``line`` is not a single non-empty line holding a JSON
            object with unique keys and finite numbers, or the record is
            otherwise malformed (see :func:`redact_record`).
    """
    if not isinstance(line, str):
        raise LogRedactError(f"line must be a string, got {type(line).__name__}")
    if not line.strip():
        raise LogRedactError("line must not be empty")
    if "\n" in line or "\r" in line:
        raise LogRedactError("line must not contain line breaks")
    try:
        record = json.loads(line, object_pairs_hook=_unique_pairs, parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        raise LogRedactError(f"line is not valid JSON: {exc.msg}") from None
    except RecursionError:
        raise LogRedactError("line nests too deeply") from None
    if not isinstance(record, dict):
        raise LogRedactError("line must hold a JSON object")
    result = redact_record(record, config)
    return json.dumps(result.record, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _check_config(config: RedactionConfig | None) -> RedactionConfig:
    if config is None:
        return RedactionConfig()
    if not isinstance(config, RedactionConfig):
        raise LogRedactError(f"config must be a RedactionConfig, got {type(config).__name__}")
    return config


def _normalize_keys(keys: Iterable[str]) -> tuple[str, ...]:
    if isinstance(keys, (str, bytes)) or not isinstance(keys, Iterable):
        raise LogRedactError("sensitive_keys must be an iterable of strings")
    normalized = set()
    for key in keys:
        if not isinstance(key, str) or not key or key != key.strip():
            raise LogRedactError(f"sensitive key must be a non-empty string without surrounding whitespace, got {key!r}")
        normalized.add(_normalize_key(key))
    return tuple(sorted(normalized))


def _normalize_key(key: str) -> str:
    return key.lower().replace("-", "_")


def _validate(value: Any, depth: int, path: str, max_depth: int) -> None:
    if isinstance(value, Mapping):
        if depth > max_depth:
            raise LogRedactError(f"record nests deeper than {max_depth} at {path or '/'}")
        for key, item in value.items():
            if not isinstance(key, str):
                raise LogRedactError(f"key at {path or '/'} must be a string, got {type(key).__name__}")
            _validate(item, depth + 1, _child(path, key), max_depth)
    elif isinstance(value, list):
        if depth > max_depth:
            raise LogRedactError(f"record nests deeper than {max_depth} at {path or '/'}")
        for index, item in enumerate(value):
            _validate(item, depth + 1, _child(path, str(index)), max_depth)
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise LogRedactError(f"value at {path} must be a finite number")
    elif value is not None and not isinstance(value, (str, int)):
        raise LogRedactError(f"value at {path} is not JSON: {type(value).__name__}")


def _redact(value: Any, path: str, config: RedactionConfig, found: set[Redaction]) -> Any:
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, item in value.items():
            child = _child(path, key)
            if _normalize_key(key) in config.sensitive_keys:
                result[key] = config.mask
                found.add(Redaction(child, SENSITIVE_KEY_RULE))
            else:
                result[key] = _redact(item, child, config, found)
        return result
    if isinstance(value, list):
        return [_redact(item, _child(path, str(i)), config, found) for i, item in enumerate(value)]
    if isinstance(value, str):
        return _redact_text(value, path, config.mask, found)
    return value


def _redact_text(text: str, path: str, mask: str, found: set[Redaction]) -> str:
    for name, pattern, replacer in _RULES:
        updated = pattern.sub(lambda m: replacer(m, mask), text)
        if updated != text:
            found.add(Redaction(path, name))
            text = updated
    return text


def _child(path: str, token: str) -> str:
    return path + "/" + token.replace("~", "~0").replace("/", "~1")


def _unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise LogRedactError(f"duplicate key {key!r}")
        result[key] = value
    return result


def _reject_constant(name: str) -> Any:
    raise LogRedactError(f"non-finite number {name} is not allowed")
