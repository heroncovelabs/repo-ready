"""Redact secrets from structured JSON log records (variant d28f-148).

``redact_record(record)`` walks a JSON-compatible log record and returns a
``RedactionResult`` holding a redacted copy plus the list of redactions made:

- values under secret-named keys (``password``, ``api_key``, ``Authorization``,
  ``clientSecret``, ...) are replaced wholesale;
- inside every other string, bearer tokens, well-known API key shapes, URL
  credentials, ``key=value`` secret assignments and email addresses are
  replaced in place.

``redact_json_line(line)`` does the same for one serialized JSON object and
re-serializes it with sorted keys. Object keys are visited in sorted order and
redactions are reported by RFC 6901 JSON pointer, so output is deterministic.
Only the Python standard library is used.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "DEFAULT_SENSITIVE_KEYS",
    "REDACTED",
    "LogRedactError",
    "Redaction",
    "RedactionConfig",
    "RedactionResult",
    "redact_json_line",
    "redact_record",
    "redact_text",
]

REDACTED = "[REDACTED]"

# Fragments of a compacted (lower-cased, alphanumeric-only) key name that mark it as secret.
DEFAULT_SENSITIVE_KEYS = frozenset(
    {"accesskey", "apikey", "authorization", "credential", "passwd", "password", "privatekey", "secret", "token"}
)

# (rule, pattern) applied to every string in order. Each pattern's ``secret``
# group is replaced; text outside that group is kept.
_TEXT_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("bearer-token", re.compile(r"\bBearer\s+(?P<secret>[A-Za-z0-9\-._~+/]+=*)", re.IGNORECASE)),
    ("aws-access-key-id", re.compile(r"\b(?P<secret>(?:AKIA|ASIA)[0-9A-Z]{16})\b")),
    ("github-token", re.compile(r"\b(?P<secret>gh[oprsu]_[A-Za-z0-9]{36,})\b")),
    ("slack-token", re.compile(r"\b(?P<secret>xox[abposr]-[A-Za-z0-9-]{10,})\b")),
    ("openai-api-key", re.compile(r"\b(?P<secret>sk-[A-Za-z0-9_-]{20,})\b")),
    ("url-credentials", re.compile(r"\b[a-z][a-z0-9+.-]*://[^\s/:@]+:(?P<secret>[^\s/@]+)@", re.IGNORECASE)),
    (
        "secret-assignment",
        re.compile(
            r"(?i)\b(?:api[_-]?key|access[_-]?key|passwd|password|secret|token)\s*[:=]\s*"
            r"(?P<secret>[^\s,;&\"']+)"
        ),
    ),
    ("email", re.compile(r"\b(?P<secret>[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})\b")),
)

_NON_ALNUM = re.compile(r"[^a-z0-9]")


class LogRedactError(ValueError):
    """Raised for malformed records or invalid configuration."""


@dataclass(frozen=True)
class RedactionConfig:
    """Options for ``redact_record``.

    ``sensitive_keys`` are fragments matched against compacted key names;
    ``max_depth`` bounds container nesting (the record itself is depth 1).
    """

    sensitive_keys: frozenset[str] = DEFAULT_SENSITIVE_KEYS
    placeholder: str = REDACTED
    max_depth: int = 32

    def __post_init__(self) -> None:
        keys = self.sensitive_keys
        if isinstance(keys, str) or not isinstance(keys, Iterable):
            raise LogRedactError("sensitive_keys must be an iterable of strings")
        normalized = set()
        for key in keys:
            if not isinstance(key, str):
                raise LogRedactError(f"sensitive key must be a string, got {type(key).__name__}")
            compact = _compact(key)
            if not compact:
                raise LogRedactError(f"sensitive key {key!r} has no alphanumeric characters")
            normalized.add(compact)
        object.__setattr__(self, "sensitive_keys", frozenset(normalized))
        if not isinstance(self.placeholder, str) or not self.placeholder.strip():
            raise LogRedactError("placeholder must be a non-empty string")
        if "\n" in self.placeholder or "\r" in self.placeholder:
            raise LogRedactError("placeholder must be a single line")
        if isinstance(self.max_depth, bool) or not isinstance(self.max_depth, int) or self.max_depth < 1:
            raise LogRedactError("max_depth must be a positive integer")


@dataclass(frozen=True, order=True)
class Redaction:
    """One redaction: the JSON pointer of the value and the rule that fired."""

    path: str
    rule: str


@dataclass(frozen=True)
class RedactionResult:
    """A redacted copy of a record and the redactions applied, in path order."""

    record: dict[str, Any]
    redactions: tuple[Redaction, ...] = ()

    @property
    def changed(self) -> bool:
        return bool(self.redactions)


def redact_text(text: str, placeholder: str = REDACTED) -> tuple[str, tuple[str, ...]]:
    """Redact secret patterns in ``text``; return the new text and fired rule names."""
    if not isinstance(text, str):
        raise LogRedactError(f"text must be a string, got {type(text).__name__}")
    if not isinstance(placeholder, str) or not placeholder:
        raise LogRedactError("placeholder must be a non-empty string")
    fired: list[str] = []
    for rule, pattern in _TEXT_RULES:
        hits = 0

        def replace(match: re.Match[str]) -> str:
            nonlocal hits
            if match.group("secret") == placeholder:  # already redacted
                return match.group(0)
            hits += 1
            start, end = match.span("secret")
            offset = match.start()
            whole = match.group(0)
            return whole[: start - offset] + placeholder + whole[end - offset :]

        text = pattern.sub(replace, text)
        if hits:
            fired.append(rule)
    return text, tuple(fired)


def redact_record(record: Mapping[str, Any], config: RedactionConfig | None = None) -> RedactionResult:
    """Return a redacted copy of the JSON-compatible ``record``."""
    if config is None:
        config = RedactionConfig()
    elif not isinstance(config, RedactionConfig):
        raise LogRedactError("config must be a RedactionConfig")
    if not isinstance(record, Mapping):
        raise LogRedactError(f"record must be a mapping, got {type(record).__name__}")
    redactions: list[Redaction] = []
    redacted = _walk(record, "", 1, config, redactions)
    return RedactionResult(record=redacted, redactions=tuple(sorted(redactions)))


def redact_json_line(line: str, config: RedactionConfig | None = None) -> str:
    """Redact one JSON object log line and re-serialize it with sorted keys."""
    if not isinstance(line, str):
        raise LogRedactError(f"line must be a string, got {type(line).__name__}")
    if not line.strip():
        raise LogRedactError("line is empty")
    try:
        record = json.loads(line, parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        raise LogRedactError(f"line is not valid JSON: {exc.msg}") from None
    if not isinstance(record, dict):
        raise LogRedactError("line must hold a JSON object")
    result = redact_record(record, config)
    return json.dumps(result.record, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _walk(value: Any, path: str, depth: int, config: RedactionConfig, redactions: list[Redaction]) -> Any:
    if isinstance(value, Mapping):
        _check_depth(path, depth, config)
        out: dict[str, Any] = {}
        for key in sorted(_checked_keys(value, path)):
            child = f"{path}/{_escape_pointer(key)}"
            if _is_sensitive(key, config):
                _walk(value[key], child, depth + 1, config, [])  # validate only
                if value[key] != config.placeholder:  # already redacted
                    redactions.append(Redaction(child, "sensitive-key"))
                out[key] = config.placeholder
            else:
                out[key] = _walk(value[key], child, depth + 1, config, redactions)
        return out
    if isinstance(value, list | tuple):
        _check_depth(path, depth, config)
        return [_walk(item, f"{path}/{index}", depth + 1, config, redactions) for index, item in enumerate(value)]
    if isinstance(value, str):
        text, rules = redact_text(value, config.placeholder)
        redactions.extend(Redaction(path, rule) for rule in rules)
        return text
    if isinstance(value, float) and not math.isfinite(value):
        raise LogRedactError(f"non-finite number at {path or '/'}")
    if value is None or isinstance(value, bool | int | float):
        return value
    raise LogRedactError(f"unsupported value of type {type(value).__name__} at {path or '/'}")


def _checked_keys(mapping: Mapping[Any, Any], path: str) -> list[str]:
    keys = list(mapping)
    for key in keys:
        if not isinstance(key, str):
            raise LogRedactError(f"object key {key!r} at {path or '/'} is not a string")
    return keys


def _check_depth(path: str, depth: int, config: RedactionConfig) -> None:
    if depth > config.max_depth:
        raise LogRedactError(f"record nesting exceeds max_depth={config.max_depth} at {path or '/'}")


def _is_sensitive(key: str, config: RedactionConfig) -> bool:
    compact = _compact(key)
    return any(fragment in compact for fragment in config.sensitive_keys)


def _compact(key: str) -> str:
    return _NON_ALNUM.sub("", key.lower())


def _escape_pointer(key: str) -> str:
    return key.replace("~", "~0").replace("/", "~1")


def _reject_constant(name: str) -> Any:
    raise LogRedactError(f"non-finite number {name} is not allowed")
