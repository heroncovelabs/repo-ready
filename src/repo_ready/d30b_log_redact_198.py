"""Redact secrets from structured JSON log records (variant d30b-198).

``redact_record(record)`` walks a JSON-compatible log record and returns a
``RedactionResult`` holding a redacted copy plus the list of redactions made:

- values stored under secret-named keys (``password``, ``api_key``,
  ``Authorization``, ``clientSecret``, ...) are replaced wholesale;
- inside every other string, bearer tokens, well-known API key shapes (AWS
  access key ids, GitHub and Slack tokens), passwords embedded in URLs,
  ``key=value`` credential assignments and email addresses are replaced.

``redact_log_line(line)`` does the same for a single JSON object encoded as
one line of text and returns the redacted line in canonical form (sorted
keys, compact separators), so equal inputs always give byte-identical output.

Malformed input (non-object records, non-string keys, duplicate keys,
non-finite numbers, unsupported value types, nesting beyond ``max_depth``)
raises ``LogRedactError``; error messages never echo record values. Only the
Python standard library is used.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "REDACTED",
    "LogRedactError",
    "Redaction",
    "RedactionConfig",
    "RedactionResult",
    "redact_log_line",
    "redact_record",
]

REDACTED = "[REDACTED]"
MAX_DEPTH_LIMIT = 256

# Fragments of a compacted (lower-cased, alphanumeric-only) key name that mark it as secret.
_SECRET_KEY_FRAGMENTS = frozenset(
    {"apikey", "authorization", "credential", "passwd", "password", "privatekey", "secret", "token"}
)

_URL_CREDENTIALS = re.compile(r"(?P<keep>\b[A-Za-z][A-Za-z0-9+.-]*://[^\s/:@]+:)(?P<value>[^\s/@]+)(?=@)")
_BEARER = re.compile(r"(?P<keep>\bBearer\s+)(?P<value>[A-Za-z0-9\-._~+/]+=*)", re.IGNORECASE)
_API_KEYS = re.compile(
    r"(?P<keep>)(?P<value>\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"
    r"|\bgh[oprsu]_[A-Za-z0-9]{36,}\b"
    r"|\bxox[abposr]-[A-Za-z0-9-]{10,})"
)
_ASSIGNMENT = re.compile(
    r"(?P<keep>\b(?:api[_-]?key|access[_-]?token|auth[_-]?token|token|secret|passwd|password)\s*[=:]\s*)"
    r"(?!Bearer\s)(?P<value>[^\s,;&\"']+)",
    re.IGNORECASE,
)
_EMAIL = re.compile(r"(?P<keep>)(?P<value>\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b)")

# Applied in this order: URL credentials before emails so ``user:pw@host`` is not read as an address.
_STRING_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("url-credentials", _URL_CREDENTIALS),
    ("bearer-token", _BEARER),
    ("api-key", _API_KEYS),
    ("credential-assignment", _ASSIGNMENT),
    ("email", _EMAIL),
)

_KEY_NAME = re.compile(r"[A-Za-z0-9_.-]+")

Path = tuple[str | int, ...]


class LogRedactError(ValueError):
    """Raised when a log record or redaction option is malformed."""


@dataclass(frozen=True)
class RedactionConfig:
    """Options for ``redact_record``.

    ``extra_secret_keys`` lists further key names (letters, digits, ``_``,
    ``.``, ``-``) whose values are always redacted; they are compared in the
    same compacted, case-insensitive form as the built-in names.
    """

    placeholder: str = REDACTED
    extra_secret_keys: frozenset[str] = frozenset()
    max_depth: int = 32

    def __post_init__(self) -> None:
        if not isinstance(self.placeholder, str) or not self.placeholder:
            raise LogRedactError("placeholder must be a non-empty string")
        if not self.placeholder.isprintable():
            raise LogRedactError("placeholder must not contain control characters")
        if not isinstance(self.extra_secret_keys, frozenset):
            raise LogRedactError("extra_secret_keys must be a frozenset of strings")
        for key in self.extra_secret_keys:
            if not isinstance(key, str) or not _KEY_NAME.fullmatch(key) or not _compact(key):
                raise LogRedactError("extra_secret_keys entries must be key names of letters, digits, '_', '.' or '-'")
        max_depth = self.max_depth
        if isinstance(max_depth, bool) or not isinstance(max_depth, int):
            raise LogRedactError("max_depth must be an integer")
        if not 1 <= max_depth <= MAX_DEPTH_LIMIT:
            raise LogRedactError(f"max_depth must be between 1 and {MAX_DEPTH_LIMIT}")


@dataclass(frozen=True)
class Redaction:
    """One redaction: where in the record (``path``) and which ``rule`` fired."""

    path: Path
    rule: str


@dataclass(frozen=True)
class RedactionResult:
    """A redacted copy of a record (keys sorted) and the redactions applied, in traversal order."""

    record: dict[str, Any]
    redactions: tuple[Redaction, ...]

    @property
    def redacted(self) -> bool:
        return bool(self.redactions)


def _compact(key: str) -> str:
    return "".join(ch for ch in key.lower() if ch.isascii() and ch.isalnum())


def _is_secret_key(key: str, extra: frozenset[str]) -> bool:
    compact = _compact(key)
    return any(fragment in compact for fragment in _SECRET_KEY_FRAGMENTS) or compact in extra


def _redact_string(text: str, placeholder: str, path: Path, found: list[Redaction]) -> str:
    for rule, pattern in _STRING_RULES:
        hit = False

        def replace(match: re.Match[str]) -> str:
            nonlocal hit
            if match.group("value") == placeholder:
                return match.group(0)
            hit = True
            return match.group("keep") + placeholder

        text = pattern.sub(replace, text)
        if hit:
            found.append(Redaction(path, rule))
    return text


def _location(path: Path) -> str:
    return "$" + "".join(f"[{part}]" if isinstance(part, int) else f".{part}" for part in path)


class _Walker:
    def __init__(self, config: RedactionConfig) -> None:
        self.config = config
        self.extra = frozenset(_compact(key) for key in config.extra_secret_keys)
        self.found: list[Redaction] = []

    def visit(self, value: Any, path: Path, depth: int, redacting: bool) -> Any:
        """Validate ``value`` and return its redacted copy (or ``value`` itself when not redacting)."""
        if value is None or isinstance(value, (bool, int)):
            return value
        if isinstance(value, float):
            if not math.isfinite(value):
                raise LogRedactError(f"non-finite number at {_location(path)}")
            return value
        if isinstance(value, str):
            return _redact_string(value, self.config.placeholder, path, self.found) if redacting else value
        if depth >= self.config.max_depth:
            raise LogRedactError(f"record nesting exceeds max_depth {self.config.max_depth} at {_location(path)}")
        if isinstance(value, list):
            return [self.visit(item, path + (index,), depth + 1, redacting) for index, item in enumerate(value)]
        if isinstance(value, dict):
            return self.visit_object(value, path, depth, redacting)
        raise LogRedactError(f"unsupported value type {type(value).__name__} at {_location(path)}")

    def visit_object(self, value: dict[Any, Any], path: Path, depth: int, redacting: bool) -> dict[str, Any]:
        for key in value:
            if not isinstance(key, str):
                raise LogRedactError(f"non-string key of type {type(key).__name__} at {_location(path)}")
        result: dict[str, Any] = {}
        for key in sorted(value):
            child_path = path + (key,)
            child = value[key]
            if redacting and child is not None and _is_secret_key(key, self.extra):
                # Still validate the secret subtree so malformed records are rejected consistently.
                self.visit(child, child_path, depth + 1, redacting=False)
                self.found.append(Redaction(child_path, "secret-key"))
                result[key] = self.config.placeholder
            else:
                result[key] = self.visit(child, child_path, depth + 1, redacting)
        return result


def redact_record(record: Mapping[str, Any], config: RedactionConfig | None = None) -> RedactionResult:
    """Return a redacted copy of ``record`` and the redactions applied.

    ``record`` must be a mapping with string keys whose values are JSON types
    (``None``, ``bool``, ``int``, finite ``float``, ``str``, ``list``, ``dict``).
    Values under secret-named keys are replaced unless they are ``None``.
    The input is never modified.
    """
    if config is None:
        config = RedactionConfig()
    elif not isinstance(config, RedactionConfig):
        raise LogRedactError("config must be a RedactionConfig")
    if not isinstance(record, Mapping):
        raise LogRedactError("record must be a JSON object")
    walker = _Walker(config)
    redacted = walker.visit(dict(record), (), 0, redacting=True)
    return RedactionResult(redacted, tuple(walker.found))


def _reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise LogRedactError("duplicate key in log line")
        result[key] = value
    return result


def _reject_constant(name: str) -> Any:
    raise LogRedactError("non-finite number in log line")


def redact_log_line(line: str, config: RedactionConfig | None = None) -> str:
    """Redact one JSON log line and return it in canonical form.

    The line must be a single JSON object with no surrounding whitespace and
    no line breaks; the output uses sorted keys and compact separators.
    """
    if not isinstance(line, str):
        raise LogRedactError("log line must be a string")
    if not line:
        raise LogRedactError("log line is empty")
    if line != line.strip() or "\n" in line or "\r" in line:
        raise LogRedactError("log line must not contain line breaks or surrounding whitespace")
    try:
        record = json.loads(line, object_pairs_hook=_reject_duplicates, parse_constant=_reject_constant)
    except json.JSONDecodeError:
        raise LogRedactError("log line is not valid JSON") from None
    except RecursionError:
        raise LogRedactError("log line nesting is too deep to parse") from None
    if not isinstance(record, dict):
        raise LogRedactError("log line must be a JSON object")
    result = redact_record(record, config)
    return json.dumps(result.record, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
