"""Redact secrets from structured JSON log records (variant d30b-048).

``redact_record(record)`` walks a JSON-compatible log record and returns a
redacted copy together with a report of what was hidden:

- values stored under secret-named keys (``password``, ``api_key``,
  ``Authorization``, ``clientSecret``, ...) are replaced wholesale;
- inside every other string, bearer/basic credentials, well-known API key
  shapes (AWS, GitHub, Slack, ``sk-`` keys), JWTs, passwords embedded in URLs,
  inline ``password=...`` style assignments and email addresses are replaced
  by the placeholder.

``redact_json_line(line)`` does the same for one serialized JSON log line and
returns canonical JSON (sorted keys, compact separators). Input is validated
strictly: non-JSON values, non-finite floats, duplicate keys, non-string keys
and over-deep nesting raise ``LogRedactError``. Only the Python standard
library is used, and output is deterministic: object keys are visited in
sorted order and rules always run in the same order.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass

__all__ = [
    "REDACTED",
    "RULES",
    "LogRedactError",
    "Redaction",
    "RedactionConfig",
    "RedactionResult",
    "redact_json_line",
    "redact_record",
    "redact_string",
]

REDACTED = "[REDACTED]"

MAX_DEPTH_LIMIT = 256
MAX_PLACEHOLDER_LENGTH = 64

# Fragments of a compacted (lower-cased, alphanumeric-only) key name that mark it as secret.
DEFAULT_SENSITIVE_KEYS = (
    "accesskey",
    "apikey",
    "authorization",
    "credential",
    "passwd",
    "password",
    "privatekey",
    "secret",
    "token",
)

_KEY_NAME = re.compile(r"[A-Za-z0-9_.-]{1,64}")

# (rule, pattern) applied in order to every string value. Each pattern exposes
# the part to hide as the named group ``secret``; the rest of the match is kept.
_STRING_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "url-credential",
        re.compile(r"\b[a-z][a-z0-9+.-]*://[^\s/:@]+:(?P<secret>[^\s/@]+)@", re.IGNORECASE),
    ),
    (
        "bearer-token",
        re.compile(r"\b(?:Bearer|Basic)\s+(?P<secret>[A-Za-z0-9._~+/-]{8,}=*)", re.IGNORECASE),
    ),
    (
        "jwt",
        re.compile(r"(?P<secret>\beyJ[A-Za-z0-9_-]+\.eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+)"),
    ),
    (
        "api-key",
        re.compile(
            r"(?P<secret>\b(?:"
            r"(?:AKIA|ASIA)[0-9A-Z]{16}"
            r"|gh[oprsu]_[A-Za-z0-9]{36,}"
            r"|xox[abposr]-[A-Za-z0-9-]{10,}"
            r"|sk-[A-Za-z0-9_-]{20,}"
            r")\b)"
        ),
    ),
    (
        "credential-assignment",
        re.compile(
            r"\b(?:password|passwd|pwd|secret|api[_-]?key|token)\s*[=:]\s*(?P<secret>[^\s&;,\"']+)",
            re.IGNORECASE,
        ),
    ),
    (
        "email",
        re.compile(r"(?P<secret>\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b)"),
    ),
)

SENSITIVE_KEY_RULE = "sensitive-key"
RULES = (SENSITIVE_KEY_RULE, *(rule for rule, _ in _STRING_RULES))


class LogRedactError(ValueError):
    """Raised when a record, line or configuration is malformed."""


def _compact(key: str) -> str:
    return "".join(ch for ch in key.lower() if ch.isalnum())


@dataclass(frozen=True)
class RedactionConfig:
    """Options controlling redaction.

    ``extra_sensitive_keys`` adds key names (compared case- and
    punctuation-insensitively, as substrings) on top of the defaults.
    ``max_depth`` bounds nesting of objects and arrays below the record root.
    """

    placeholder: str = REDACTED
    extra_sensitive_keys: tuple[str, ...] = ()
    redact_emails: bool = True
    max_depth: int = 32

    def __post_init__(self) -> None:
        if not isinstance(self.placeholder, str):
            raise LogRedactError("placeholder must be a string")
        if not self.placeholder or len(self.placeholder) > MAX_PLACEHOLDER_LENGTH:
            raise LogRedactError(f"placeholder must be 1 to {MAX_PLACEHOLDER_LENGTH} characters")
        if not self.placeholder.isprintable():
            raise LogRedactError("placeholder must not contain control characters")
        if not isinstance(self.extra_sensitive_keys, tuple):
            raise LogRedactError("extra_sensitive_keys must be a tuple of strings")
        for key in self.extra_sensitive_keys:
            if not isinstance(key, str) or not _KEY_NAME.fullmatch(key) or not _compact(key):
                raise LogRedactError(f"invalid sensitive key name: {key!r}")
        if not isinstance(self.redact_emails, bool):
            raise LogRedactError("redact_emails must be a bool")
        if isinstance(self.max_depth, bool) or not isinstance(self.max_depth, int):
            raise LogRedactError("max_depth must be an int")
        if not 1 <= self.max_depth <= MAX_DEPTH_LIMIT:
            raise LogRedactError(f"max_depth must be between 1 and {MAX_DEPTH_LIMIT}")

    @property
    def sensitive_fragments(self) -> tuple[str, ...]:
        extra = (_compact(key) for key in self.extra_sensitive_keys)
        return tuple(sorted(set(DEFAULT_SENSITIVE_KEYS).union(extra)))


@dataclass(frozen=True)
class Redaction:
    """``count`` secrets hidden by ``rule`` at JSON pointer ``pointer``."""

    pointer: str
    rule: str
    count: int


@dataclass(frozen=True)
class RedactionResult:
    record: dict[str, object]
    redactions: tuple[Redaction, ...]

    @property
    def total(self) -> int:
        return sum(item.count for item in self.redactions)


def _resolve_config(config: RedactionConfig | None) -> RedactionConfig:
    if config is None:
        return RedactionConfig()
    if not isinstance(config, RedactionConfig):
        raise LogRedactError(f"config must be a RedactionConfig, got {type(config).__name__}")
    return config


def _escape_pointer(token: str) -> str:
    return token.replace("~", "~0").replace("/", "~1")


def _redact_text(value: str, config: RedactionConfig) -> tuple[str, list[tuple[str, int]]]:
    hits: list[tuple[str, int]] = []
    for rule, pattern in _STRING_RULES:
        if rule == "email" and not config.redact_emails:
            continue
        count = 0

        def replace(match: re.Match[str]) -> str:
            nonlocal count
            if match.group("secret") == config.placeholder:
                return match.group(0)
            count += 1
            start, end = match.span("secret")
            offset = match.start()
            whole = match.group(0)
            return whole[: start - offset] + config.placeholder + whole[end - offset :]

        value = pattern.sub(replace, value)
        if count:
            hits.append((rule, count))
    return value, hits


def redact_string(value: str, config: RedactionConfig | None = None) -> str:
    """Return ``value`` with every secret pattern replaced by the placeholder."""
    if not isinstance(value, str):
        raise LogRedactError(f"expected a string, got {type(value).__name__}")
    return _redact_text(value, _resolve_config(config))[0]


def _is_sensitive(key: str, fragments: tuple[str, ...]) -> bool:
    compact = _compact(key)
    return any(fragment in compact for fragment in fragments)


def _walk(
    value: object,
    pointer: str,
    depth: int,
    config: RedactionConfig,
    fragments: tuple[str, ...],
    out: list[Redaction],
) -> object:
    if value is None or isinstance(value, bool | int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise LogRedactError(f"non-finite number at {pointer or '/'}")
        return value
    if isinstance(value, str):
        redacted, hits = _redact_text(value, config)
        out.extend(Redaction(pointer, rule, count) for rule, count in hits)
        return redacted
    if not isinstance(value, dict | list):
        raise LogRedactError(f"unsupported value of type {type(value).__name__} at {pointer or '/'}")
    if depth >= config.max_depth:
        raise LogRedactError(f"record nested deeper than {config.max_depth} at {pointer or '/'}")
    if isinstance(value, list):
        return [_walk(item, f"{pointer}/{index}", depth + 1, config, fragments, out) for index, item in enumerate(value)]
    for key in value:
        if not isinstance(key, str):
            raise LogRedactError(f"object key must be a string at {pointer or '/'}: {key!r}")
    result: dict[str, object] = {}
    for key in sorted(value):
        child_pointer = f"{pointer}/{_escape_pointer(key)}"
        child = value[key]
        if child is not None and _is_sensitive(key, fragments):
            _walk(child, child_pointer, depth + 1, config, fragments, [])  # still validate
            result[key] = config.placeholder
            out.append(Redaction(child_pointer, SENSITIVE_KEY_RULE, 1))
        else:
            result[key] = _walk(child, child_pointer, depth + 1, config, fragments, out)
    return result


def redact_record(record: dict[str, object], config: RedactionConfig | None = None) -> RedactionResult:
    """Return a redacted copy of ``record`` (keys sorted) and what was hidden.

    Values under secret-named keys become the placeholder unless they are
    ``null``. Redactions are reported in traversal order: object keys sorted,
    array items by index, string rules in ``RULES`` order.
    """
    config = _resolve_config(config)
    if not isinstance(record, dict):
        raise LogRedactError(f"record must be a JSON object, got {type(record).__name__}")
    out: list[Redaction] = []
    redacted = _walk(record, "", -1, config, config.sensitive_fragments, out)
    assert isinstance(redacted, dict)
    return RedactionResult(record=redacted, redactions=tuple(out))


def _reject_constant(name: str) -> object:
    raise LogRedactError(f"non-finite number {name} is not valid JSON")


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise LogRedactError(f"duplicate key {key!r} in log line")
        result[key] = value
    return result


def redact_json_line(line: str, config: RedactionConfig | None = None) -> str:
    """Redact one JSON log line and return it as canonical compact JSON.

    The line must hold exactly one JSON object and no line breaks (a trailing
    newline is rejected too).
    """
    if not isinstance(line, str):
        raise LogRedactError(f"log line must be a string, got {type(line).__name__}")
    if not line.strip():
        raise LogRedactError("log line is empty")
    if "\n" in line or "\r" in line:
        raise LogRedactError("log line must not contain line breaks")
    try:
        record = json.loads(line, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        raise LogRedactError(f"malformed JSON log line: {exc.msg}") from exc
    except RecursionError as exc:
        raise LogRedactError("log line is nested too deeply") from exc
    result = redact_record(record, config)
    return json.dumps(result.record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
