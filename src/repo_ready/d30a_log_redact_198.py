"""Redact secrets from structured JSON log records (variant d30a-198).

``redact_record(record)`` walks a JSON-compatible log record and returns a
redacted copy together with a report of what was redacted:

- the whole value of any key whose name looks secret (``password``,
  ``api_key``, ``Authorization``, ``clientSecret``, ...) is replaced;
- inside every other string, bearer tokens, well-known API key shapes (AWS
  access key ids, GitHub and Slack tokens), ``key=value`` credential
  assignments, credentials embedded in URLs and email addresses are replaced.

``parse_log_line`` turns one JSON log line into a record and
``redact_json_line`` combines both steps. Malformed input raises
``LogRedactError``; its messages name the offending location but never echo
input values. Output is deterministic: object keys are emitted in sorted order
and redactions are reported in traversal order (sorted keys, list indices,
then rule order). Only the Python standard library is used.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Union

__all__ = [
    "DEFAULT_SENSITIVE_KEY_FRAGMENTS",
    "REDACTED",
    "LogRedactError",
    "Redaction",
    "RedactionConfig",
    "RedactionResult",
    "parse_log_line",
    "redact_json_line",
    "redact_record",
    "redact_text",
]

REDACTED = "[REDACTED]"

# Fragments of a compacted (lower-cased, alphanumeric-only) key name that mark its value as secret.
DEFAULT_SENSITIVE_KEY_FRAGMENTS: tuple[str, ...] = (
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

MAX_DEPTH_LIMIT = 256
SENSITIVE_KEY_RULE = "sensitive_key"

JsonValue = Union[None, bool, int, float, str, list["JsonValue"], dict[str, "JsonValue"]]
PathPart = Union[str, int]

_FRAGMENT = re.compile(r"[a-z0-9]+")
_PLACEHOLDER = re.compile(r"[^\x00-\x1f\x7f]+")
_NON_ALNUM = re.compile(r"[^a-z0-9]")

_CREDENTIAL_KEYS = (
    r"(?<![A-Za-z0-9])(?:api[_-]?key|access[_-]?key|secret[_-]?key|client[_-]?secret"
    r"|(?:access|auth|refresh)[_-]?token|token|secret|password|passwd|pwd)"
)

# (rule, patterns) applied in this order; every pattern captures the secret part as ``value``.
_TEXT_RULES: tuple[tuple[str, tuple[re.Pattern[str], ...]], ...] = (
    (
        "url_credentials",
        (re.compile(r"\b[a-z][a-z0-9+.-]*://[^\s/:@]+:(?P<value>[^\s/@]+)@", re.IGNORECASE),),
    ),
    (
        "bearer_token",
        (re.compile(r"\bbearer\s+(?P<value>[A-Za-z0-9\-._~+/]+=*)", re.IGNORECASE),),
    ),
    (
        "api_key",
        (
            re.compile(r"\b(?P<value>(?:AKIA|ASIA)[0-9A-Z]{16})\b"),
            re.compile(r"\b(?P<value>gh[oprsu]_[A-Za-z0-9]{36,})\b"),
            re.compile(r"\b(?P<value>xox[abposr]-[A-Za-z0-9-]{10,})"),
        ),
    ),
    (
        "credential",
        (
            re.compile(_CREDENTIAL_KEYS + r"\s*[:=]\s*(?P<quote>[\"'])(?P<value>(?:(?!(?P=quote)).)+)(?P=quote)", re.IGNORECASE),
            re.compile(_CREDENTIAL_KEYS + r"\s*[:=]\s*(?P<value>[^\s,;&\"']+)", re.IGNORECASE),
        ),
    ),
    (
        "email",
        (re.compile(r"(?<![A-Za-z0-9._%+-])(?P<value>[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,})\b"),),
    ),
)


class LogRedactError(ValueError):
    """Raised when a log record, log line or configuration is malformed."""


@dataclass(frozen=True)
class RedactionConfig:
    """Redaction settings.

    ``sensitive_key_fragments`` are lower-case alphanumeric fragments matched
    against compacted key names; ``max_depth`` bounds container nesting, with
    the top-level record at depth 1.
    """

    placeholder: str = REDACTED
    sensitive_key_fragments: tuple[str, ...] = DEFAULT_SENSITIVE_KEY_FRAGMENTS
    max_depth: int = 32

    def __post_init__(self) -> None:
        if not isinstance(self.placeholder, str) or not _PLACEHOLDER.fullmatch(self.placeholder):
            raise LogRedactError("placeholder must be a non-empty string without control characters")
        fragments = self.sensitive_key_fragments
        if not isinstance(fragments, tuple):
            raise LogRedactError("sensitive_key_fragments must be a tuple of strings")
        for fragment in fragments:
            if not isinstance(fragment, str) or not _FRAGMENT.fullmatch(fragment):
                raise LogRedactError("sensitive_key_fragments entries must be non-empty lower-case alphanumeric strings")
        if len(set(fragments)) != len(fragments):
            raise LogRedactError("sensitive_key_fragments must not contain duplicates")
        if isinstance(self.max_depth, bool) or not isinstance(self.max_depth, int):
            raise LogRedactError("max_depth must be an integer")
        if not 1 <= self.max_depth <= MAX_DEPTH_LIMIT:
            raise LogRedactError(f"max_depth must be between 1 and {MAX_DEPTH_LIMIT}")


@dataclass(frozen=True)
class Redaction:
    """One redaction: ``path`` locates the value (keys and list indices), ``rule`` names the reason."""

    path: tuple[PathPart, ...]
    rule: str


@dataclass(frozen=True)
class RedactionResult:
    """A redacted copy of a record and the redactions applied to it."""

    record: dict[str, JsonValue]
    redactions: tuple[Redaction, ...]

    @property
    def redacted(self) -> bool:
        return bool(self.redactions)

    def to_json(self) -> str:
        """Serialise the redacted record as one compact JSON line with sorted keys."""
        return json.dumps(self.record, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def redact_text(text: str, config: RedactionConfig | None = None) -> tuple[str, tuple[str, ...]]:
    """Redact secret patterns in ``text``; return the new text and the rules that fired, in rule order."""
    if not isinstance(text, str):
        raise LogRedactError("text must be a string")
    placeholder = _config(config).placeholder
    fired: list[str] = []
    for rule, patterns in _TEXT_RULES:
        hits = 0
        for pattern in patterns:
            text, count = _substitute(pattern, text, placeholder)
            hits += count
        if hits:
            fired.append(rule)
    return text, tuple(fired)


def redact_record(record: dict[str, JsonValue], config: RedactionConfig | None = None) -> RedactionResult:
    """Return a redacted deep copy of ``record`` (the input is not modified)."""
    settings = _config(config)
    if not isinstance(record, dict):
        raise LogRedactError("record must be a JSON object (dict)")
    redactions: list[Redaction] = []
    redacted = _walk(record, (), 1, settings, redactions)
    assert isinstance(redacted, dict)
    return RedactionResult(redacted, tuple(redactions))


def parse_log_line(line: str) -> dict[str, JsonValue]:
    """Parse one JSON log line into a record, rejecting anything but a single JSON object."""
    if not isinstance(line, str):
        raise LogRedactError("line must be a string")
    if not line:
        raise LogRedactError("line must not be empty")
    if "\n" in line or "\r" in line:
        raise LogRedactError("line must not contain line breaks")
    if line != line.strip():
        raise LogRedactError("line must not have leading or trailing whitespace")
    try:
        value = json.loads(
            line, object_pairs_hook=_unique_object, parse_constant=_reject_constant, parse_float=_finite_float
        )
    except LogRedactError:
        raise
    except (ValueError, RecursionError):
        raise LogRedactError("line is not valid JSON") from None
    if not isinstance(value, dict):
        raise LogRedactError("line must hold a JSON object")
    return value


def redact_json_line(line: str, config: RedactionConfig | None = None) -> RedactionResult:
    """Parse and redact one JSON log line."""
    return redact_record(parse_log_line(line), config)


def _config(config: RedactionConfig | None) -> RedactionConfig:
    if config is None:
        return RedactionConfig()
    if not isinstance(config, RedactionConfig):
        raise LogRedactError("config must be a RedactionConfig")
    return config


def _substitute(pattern: re.Pattern[str], text: str, placeholder: str) -> tuple[str, int]:
    hits = 0

    def replace(match: re.Match[str]) -> str:
        nonlocal hits
        if match.group("value") == placeholder:
            return match.group(0)
        hits += 1
        start, end = match.start("value") - match.start(), match.end("value") - match.start()
        whole = match.group(0)
        return whole[:start] + placeholder + whole[end:]

    return pattern.sub(replace, text), hits


def _is_sensitive_key(key: str, fragments: tuple[str, ...]) -> bool:
    compact = _NON_ALNUM.sub("", key.lower())
    return any(fragment in compact for fragment in fragments)


def _walk(
    value: object,
    path: tuple[PathPart, ...],
    depth: int,
    config: RedactionConfig,
    redactions: list[Redaction],
) -> JsonValue:
    if value is None or isinstance(value, (bool, int)):
        return value  # type: ignore[return-value]
    if isinstance(value, float):
        if not math.isfinite(value):
            raise LogRedactError(f"non-finite number at {_render(path)}")
        return value
    if isinstance(value, str):
        text, rules = redact_text(value, config)
        redactions.extend(Redaction(path, rule) for rule in rules)
        return text
    if isinstance(value, (dict, list)) and depth > config.max_depth:
        raise LogRedactError(f"nesting deeper than max_depth {config.max_depth} at {_render(path)}")
    if isinstance(value, list):
        return [_walk(item, path + (index,), depth + 1, config, redactions) for index, item in enumerate(value)]
    if isinstance(value, dict):
        for key in value:
            if not isinstance(key, str) or not key:
                raise LogRedactError(f"object keys must be non-empty strings at {_render(path)}")
        result: dict[str, JsonValue] = {}
        for key in sorted(value):
            child = path + (key,)
            if _is_sensitive_key(key, config.sensitive_key_fragments):
                _walk(value[key], child, depth + 1, config, [])  # validate without reporting nested hits
                result[key] = config.placeholder
                redactions.append(Redaction(child, SENSITIVE_KEY_RULE))
            else:
                result[key] = _walk(value[key], child, depth + 1, config, redactions)
        return result
    raise LogRedactError(f"unsupported value type {type(value).__name__} at {_render(path)}")


def _render(path: tuple[PathPart, ...]) -> str:
    return "$" + "".join(f"[{part}]" if isinstance(part, int) else f".{part}" for part in path)


def _unique_object(pairs: list[tuple[str, JsonValue]]) -> dict[str, JsonValue]:
    result: dict[str, JsonValue] = {}
    for key, value in pairs:
        if key in result:
            raise LogRedactError("line contains duplicate object keys")
        result[key] = value
    return result


def _reject_constant(name: str) -> None:
    raise LogRedactError(f"line contains non-standard JSON constant {name}")


def _finite_float(literal: str) -> float:
    number = float(literal)
    if not math.isfinite(number):
        raise LogRedactError("line contains a number outside the finite float range")
    return number
