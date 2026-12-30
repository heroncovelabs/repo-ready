"""Redact secrets from structured JSON log records (variant d30b-188).

``redact_record(record)`` returns a copy of a JSON-compatible log record in
which:

- the whole value of every sensitive key (``password``, ``api_key``,
  ``Authorization``, ...) is replaced by a placeholder; key names are compared
  case-insensitively with non-alphanumeric characters removed, so ``API-Key``
  and ``api_key`` both match ``apikey``;
- inside every other string, bearer tokens, passwords embedded in URLs,
  ``password=...`` style assignments, well-known API key shapes (AWS, GitHub,
  Slack) and email addresses are replaced by the placeholder.

Records are validated strictly before anything is redacted: keys must be
strings and values must be ``None``, ``bool``, ``int``, finite ``float``,
``str``, ``list`` or ``dict``, nested no deeper than ``max_depth``. Output keys
are sorted and redactions are reported in traversal order, so results are fully
deterministic. Only the Python standard library is used.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "DEFAULT_SENSITIVE_KEYS",
    "MAX_DEPTH_LIMIT",
    "REDACTED",
    "LogRedactError",
    "Redaction",
    "RedactionConfig",
    "RedactionResult",
    "normalize_key",
    "redact_json_line",
    "redact_record",
    "redact_records",
    "redact_text",
]

REDACTED = "[REDACTED]"
MAX_DEPTH_LIMIT = 256

# Normalized (see ``normalize_key``) key names whose values are always redacted.
DEFAULT_SENSITIVE_KEYS = frozenset(
    {
        "accesstoken",
        "apikey",
        "apisecret",
        "authorization",
        "clientsecret",
        "cookie",
        "credentials",
        "passwd",
        "password",
        "privatekey",
        "refreshtoken",
        "secret",
        "sessionid",
        "setcookie",
        "token",
        "xapikey",
        "xauthtoken",
    }
)

SENSITIVE_KEY_RULE = "sensitive-key"

# Printable ASCII without spaces, so a placeholder never splits a token in two.
_PLACEHOLDER = re.compile(r"[!-~]{1,64}")

# (rule, pattern) applied to string values in this order. Only the ``secret``
# group of each match is replaced, so surrounding context stays readable.
_TEXT_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("url-credentials", re.compile(r"\b[a-z][a-z0-9+.-]*://[^\s/:@]+:(?P<secret>[^\s/@]+)@", re.IGNORECASE)),
    ("bearer-token", re.compile(r"\bBearer\s+(?P<secret>[A-Za-z0-9._~+/-]+=*)", re.IGNORECASE)),
    (
        "credential-assignment",
        re.compile(
            r"(?<![\w.-])[\w.-]*(?:password|passwd|secret|token|api[_-]?key)[\"']?\s*[:=]\s*[\"']?"
            r"(?!bearer\s)(?P<secret>[^\s\"',;&]+)",
            re.IGNORECASE,
        ),
    ),
    ("aws-access-key", re.compile(r"\b(?P<secret>(?:AKIA|ASIA)[0-9A-Z]{16})\b")),
    ("github-token", re.compile(r"\b(?P<secret>gh[oprsu]_[A-Za-z0-9]{36,})\b")),
    ("slack-token", re.compile(r"\b(?P<secret>xox[abposr]-[A-Za-z0-9-]{10,})")),
    (
        "email",
        re.compile(r"(?<![\w.%+-])(?P<secret>[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,})\b"),
    ),
)


class LogRedactError(ValueError):
    """Raised for invalid configuration, records or JSON log lines."""


def normalize_key(key: str) -> str:
    """Lower-case ``key`` and drop every character that is not ``a-z`` or ``0-9``."""
    if not isinstance(key, str):
        raise LogRedactError(f"key must be a string, got {type(key).__name__}")
    return re.sub(r"[^a-z0-9]", "", key.lower())


@dataclass(frozen=True)
class RedactionConfig:
    """Options for redaction; ``sensitive_keys`` are normalized on construction."""

    sensitive_keys: frozenset[str] = DEFAULT_SENSITIVE_KEYS
    placeholder: str = REDACTED
    max_depth: int = 32

    def __post_init__(self) -> None:
        keys: Any = self.sensitive_keys
        if isinstance(keys, (str, bytes)) or not isinstance(keys, Iterable):
            raise LogRedactError("sensitive_keys must be a collection of strings")
        normalized = set()
        for key in keys:
            name = normalize_key(key)
            if not name:
                raise LogRedactError(f"sensitive key {key!r} has no letters or digits")
            normalized.add(name)
        object.__setattr__(self, "sensitive_keys", frozenset(normalized))

        if not isinstance(self.placeholder, str) or not _PLACEHOLDER.fullmatch(self.placeholder):
            raise LogRedactError("placeholder must be 1-64 printable ASCII characters without spaces")
        if isinstance(self.max_depth, bool) or not isinstance(self.max_depth, int):
            raise LogRedactError("max_depth must be an integer")
        if not 1 <= self.max_depth <= MAX_DEPTH_LIMIT:
            raise LogRedactError(f"max_depth must be between 1 and {MAX_DEPTH_LIMIT}, got {self.max_depth}")


@dataclass(frozen=True)
class Redaction:
    """``count`` matches of ``rule`` were redacted at JSON Pointer ``path``."""

    path: str
    rule: str
    count: int = 1


@dataclass(frozen=True)
class RedactionResult:
    """The redacted copy of a record and what was redacted, in traversal order."""

    record: dict[str, Any]
    redactions: tuple[Redaction, ...] = field(default=())

    @property
    def redacted(self) -> bool:
        return bool(self.redactions)


def _pointer(path: str, token: str | int) -> str:
    """Extend JSON Pointer ``path`` (RFC 6901) by one reference token."""
    return f"{path}/{str(token).replace('~', '~0').replace('/', '~1')}"


def _check_value(value: Any, path: str, depth: int, max_depth: int) -> None:
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise LogRedactError(f"non-finite number at {path or '/'}")
        return
    if isinstance(value, (list, dict)):
        if depth > max_depth:
            raise LogRedactError(f"record nested deeper than max_depth={max_depth} at {path or '/'}")
        if isinstance(value, list):
            for index, item in enumerate(value):
                _check_value(item, _pointer(path, index), depth + 1, max_depth)
        else:
            for key, item in value.items():
                if not isinstance(key, str):
                    raise LogRedactError(f"non-string key {key!r} at {path or '/'}")
                _check_value(item, _pointer(path, key), depth + 1, max_depth)
        return
    raise LogRedactError(f"unsupported value of type {type(value).__name__} at {path or '/'}")


def _scrub(text: str, placeholder: str) -> tuple[str, list[tuple[str, int]]]:
    """Apply every text rule to ``text``; return the result and per-rule counts."""
    counts: list[tuple[str, int]] = []
    for rule, pattern in _TEXT_RULES:
        count = 0

        def replace(match: re.Match[str]) -> str:
            nonlocal count
            if match.group("secret") == placeholder:
                return match.group(0)
            count += 1
            start, end = match.start("secret") - match.start(), match.end("secret") - match.start()
            whole = match.group(0)
            return whole[:start] + placeholder + whole[end:]

        text = pattern.sub(replace, text)
        if count:
            counts.append((rule, count))
    return text, counts


def redact_text(text: str, config: RedactionConfig | None = None) -> str:
    """Return ``text`` with every secret pattern replaced by the placeholder."""
    if not isinstance(text, str):
        raise LogRedactError(f"text must be a string, got {type(text).__name__}")
    config = config or RedactionConfig()
    return _scrub(text, config.placeholder)[0]


def _redact_value(value: Any, path: str, config: RedactionConfig, found: list[Redaction]) -> Any:
    if isinstance(value, str):
        text, counts = _scrub(value, config.placeholder)
        found.extend(Redaction(path, rule, count) for rule, count in counts)
        return text
    if isinstance(value, list):
        return [_redact_value(item, _pointer(path, index), config, found) for index, item in enumerate(value)]
    if isinstance(value, dict):
        result: dict[str, Any] = {}
        for key in sorted(value):
            item_path = _pointer(path, key)
            if normalize_key(key) in config.sensitive_keys:
                result[key] = config.placeholder
                found.append(Redaction(item_path, SENSITIVE_KEY_RULE))
            else:
                result[key] = _redact_value(value[key], item_path, config, found)
        return result
    return value


def redact_record(record: Mapping[str, Any], config: RedactionConfig | None = None) -> RedactionResult:
    """Validate ``record`` and return a redacted copy with sorted keys."""
    if not isinstance(record, Mapping):
        raise LogRedactError(f"record must be a mapping, got {type(record).__name__}")
    config = config or RedactionConfig()
    record = dict(record)
    _check_value(record, "", 1, config.max_depth)
    found: list[Redaction] = []
    redacted = _redact_value(record, "", config, found)
    return RedactionResult(record=redacted, redactions=tuple(found))


def redact_records(
    records: Sequence[Mapping[str, Any]], config: RedactionConfig | None = None
) -> tuple[RedactionResult, ...]:
    """Redact each record in order; errors name the index of the bad record."""
    if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
        raise LogRedactError("records must be a sequence of mappings")
    config = config or RedactionConfig()
    results = []
    for index, record in enumerate(records):
        try:
            results.append(redact_record(record, config))
        except LogRedactError as exc:
            raise LogRedactError(f"record {index}: {exc}") from None
    return tuple(results)


def _reject_constant(name: str) -> None:
    raise LogRedactError(f"non-finite number {name} is not valid JSON")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise LogRedactError(f"duplicate key {key!r}")
        result[key] = value
    return result


def redact_json_line(line: str, config: RedactionConfig | None = None) -> str:
    """Redact one JSON log line holding an object; return compact, key-sorted JSON.

    The line must be non-empty with no leading or trailing whitespace (including
    a trailing newline), must not repeat keys and must not use ``NaN`` or
    ``Infinity``.
    """
    if not isinstance(line, str):
        raise LogRedactError(f"line must be a string, got {type(line).__name__}")
    if not line or line != line.strip():
        raise LogRedactError("line must be non-empty without surrounding whitespace")
    try:
        record = json.loads(line, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except RecursionError:
        raise LogRedactError("line is nested too deeply") from None
    except json.JSONDecodeError as exc:
        raise LogRedactError(f"invalid JSON: {exc.msg} at column {exc.colno}") from None
    if not isinstance(record, dict):
        raise LogRedactError(f"line must hold a JSON object, got {type(record).__name__}")
    result = redact_record(record, config)
    return json.dumps(result.record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
