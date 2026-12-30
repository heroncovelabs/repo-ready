"""Redact secrets from structured JSON log records (variant d30a-148).

``redact_record(record)`` walks a JSON-compatible log record and returns a
redacted copy together with a list of what was redacted and where:

- every value stored under a sensitive key (``password``, ``api_key``,
  ``Authorization``, ``session_token``, ...) is replaced wholesale, whatever
  its type;
- every other string value is scanned for bearer tokens, well-known API key
  shapes (AWS access key ids, GitHub and Slack tokens), credentials embedded in
  URLs, ``password=...`` style assignments and email addresses.

``redact_json_line(line)`` does the same for one JSON-lines log entry and
re-serialises it canonically. Records are validated strictly: only JSON types
are accepted, keys must be strings and floats must be finite. Output object
keys are sorted and redactions are reported in traversal order, so the result
depends only on the record's content. Only the Python standard library is used.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field

__all__ = [
    "DEFAULT_SENSITIVE_KEYS",
    "REDACTED",
    "LogRedactError",
    "Redaction",
    "RedactionPolicy",
    "RedactionResult",
    "redact_json_line",
    "redact_record",
    "redact_text",
]

REDACTED = "[REDACTED]"

# Fragments of a compacted (lower-cased, alphanumeric-only) key name that mark its value as secret.
DEFAULT_SENSITIVE_KEYS: tuple[str, ...] = (
    "accesskey",
    "apikey",
    "authorization",
    "cookie",
    "credential",
    "passwd",
    "password",
    "privatekey",
    "secret",
    "token",
)

# Kept well below Python's default recursion limit, since records are walked recursively.
MAX_DEPTH_LIMIT = 256

_SENSITIVE_KEY_SHAPE = re.compile(r"[a-z0-9]+")
_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")

_BEARER = re.compile(r"\b(?P<keep>Bearer\s+)(?P<value>[A-Za-z0-9\-._~+/]+=*)", re.IGNORECASE)
_URL_CREDENTIALS = re.compile(
    r"\b(?P<keep>[a-z][a-z0-9+.-]*://[^\s/:@]+:)(?P<value>[^\s/@]+)(?=@)", re.IGNORECASE
)
_ASSIGNMENT = re.compile(
    r"\b(?P<keep>(?:api[_-]?key|access[_-]?key|passwd|password|pwd|secret|token)\s*[:=]\s*)"
    r"(?P<value>[^\s,;&\"']+)",
    re.IGNORECASE,
)
_AWS_ACCESS_KEY = re.compile(r"\b(?P<value>(?:AKIA|ASIA)[0-9A-Z]{16})\b")
_GITHUB_TOKEN = re.compile(r"\b(?P<value>gh[oprsu]_[A-Za-z0-9]{36,})\b")
_SLACK_TOKEN = re.compile(r"\b(?P<value>xox[abposr]-[A-Za-z0-9-]{10,})\b")
_EMAIL = re.compile(r"(?<![\w.%+-])(?P<value>[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,})\b")

# Applied in this order: earlier rules consume the secret so later, broader rules cannot split it.
_TEXT_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("bearer-token", _BEARER),
    ("url-credentials", _URL_CREDENTIALS),
    ("aws-access-key", _AWS_ACCESS_KEY),
    ("github-token", _GITHUB_TOKEN),
    ("slack-token", _SLACK_TOKEN),
    ("credential-assignment", _ASSIGNMENT),
    ("email", _EMAIL),
)
SENSITIVE_KEY_RULE = "sensitive-key"


class LogRedactError(ValueError):
    """Raised for an invalid policy, a malformed record or an unparsable log line."""


@dataclass(frozen=True)
class RedactionPolicy:
    """How to redact: key fragments that mark a value secret, the replacement text and the nesting limit."""

    sensitive_keys: tuple[str, ...] = DEFAULT_SENSITIVE_KEYS
    placeholder: str = REDACTED
    max_depth: int = 32

    def __post_init__(self) -> None:
        if not isinstance(self.sensitive_keys, tuple):
            raise LogRedactError("sensitive_keys must be a tuple of strings")
        for key in self.sensitive_keys:
            if not isinstance(key, str) or not _SENSITIVE_KEY_SHAPE.fullmatch(key):
                raise LogRedactError(f"sensitive key fragment must be lower-case alphanumeric: {key!r}")
        if not isinstance(self.placeholder, str) or not self.placeholder.strip():
            raise LogRedactError("placeholder must be a non-blank string")
        if _CONTROL_CHARS.search(self.placeholder):
            raise LogRedactError("placeholder must not contain control characters")
        if any(pattern.search(self.placeholder) for _, pattern in _TEXT_RULES):
            raise LogRedactError("placeholder must not itself look like a secret")
        if isinstance(self.max_depth, bool) or not isinstance(self.max_depth, int):
            raise LogRedactError("max_depth must be an integer")
        if not 1 <= self.max_depth <= MAX_DEPTH_LIMIT:
            raise LogRedactError(f"max_depth must be between 1 and {MAX_DEPTH_LIMIT}")

    def is_sensitive_key(self, key: str) -> bool:
        compact = _NON_ALNUM.sub("", key.lower())
        return any(fragment in compact for fragment in self.sensitive_keys)


@dataclass(frozen=True)
class Redaction:
    """One redaction: ``path`` is an RFC 6901 JSON pointer, ``rule`` names what matched."""

    path: str
    rule: str


@dataclass(frozen=True)
class RedactionResult:
    """The redacted record and the redactions applied, in traversal order."""

    record: dict[str, object]
    redactions: tuple[Redaction, ...] = field(default=())

    @property
    def changed(self) -> bool:
        return bool(self.redactions)


def redact_text(text: str, placeholder: str = REDACTED) -> tuple[str, tuple[str, ...]]:
    """Redact secret patterns in ``text``; return the new text and the names of the rules that fired."""
    if not isinstance(text, str):
        raise LogRedactError(f"text must be a string, got {type(text).__name__}")
    RedactionPolicy(placeholder=placeholder)  # validates the placeholder
    return _redact_text(text, placeholder)


def redact_record(record: Mapping[str, object], policy: RedactionPolicy | None = None) -> RedactionResult:
    """Return a redacted copy of ``record`` with sorted keys and the redactions applied."""
    policy = _check_policy(policy)
    if not isinstance(record, Mapping):
        raise LogRedactError(f"record must be a JSON object, got {type(record).__name__}")
    redactions: list[Redaction] = []
    redacted = _redact_value(record, "", 0, policy, redactions)
    assert isinstance(redacted, dict)
    return RedactionResult(record=redacted, redactions=tuple(redactions))


def redact_json_line(line: str, policy: RedactionPolicy | None = None) -> str:
    """Redact one JSON-lines log entry and return it as compact JSON with sorted keys."""
    policy = _check_policy(policy)
    if not isinstance(line, str):
        raise LogRedactError(f"line must be a string, got {type(line).__name__}")
    if "\n" in line or "\r" in line:
        raise LogRedactError("line must be a single line without line breaks")
    if not line.strip():
        raise LogRedactError("line must not be empty")
    try:
        record = json.loads(line, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        raise LogRedactError(f"line is not valid JSON: {exc.msg}") from None
    except RecursionError:
        raise LogRedactError("line nests too deeply to parse") from None
    if not isinstance(record, dict):
        raise LogRedactError("line must hold a JSON object")
    result = redact_record(record, policy)
    return json.dumps(result.record, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _check_policy(policy: RedactionPolicy | None) -> RedactionPolicy:
    if policy is None:
        return RedactionPolicy()
    if not isinstance(policy, RedactionPolicy):
        raise LogRedactError("policy must be a RedactionPolicy")
    return policy


def _redact_value(value: object, path: str, depth: int, policy: RedactionPolicy, out: list[Redaction]) -> object:
    if isinstance(value, Mapping):
        if depth >= policy.max_depth:
            raise LogRedactError(f"record nests deeper than {policy.max_depth} levels at {path or '/'}")
        if not all(isinstance(key, str) for key in value):
            raise LogRedactError(f"object keys must be strings at {path or '/'}")
        result: dict[str, object] = {}
        for key in sorted(value):
            child_path = f"{path}/{_escape_pointer(key)}"
            child = value[key]
            if policy.is_sensitive_key(key):
                _validate_json(child, child_path, depth + 1, policy.max_depth)
                result[key] = policy.placeholder
                out.append(Redaction(child_path, SENSITIVE_KEY_RULE))
            else:
                result[key] = _redact_value(child, child_path, depth + 1, policy, out)
        return result
    if isinstance(value, list):
        if depth >= policy.max_depth:
            raise LogRedactError(f"record nests deeper than {policy.max_depth} levels at {path or '/'}")
        return [_redact_value(item, f"{path}/{index}", depth + 1, policy, out) for index, item in enumerate(value)]
    if isinstance(value, str):
        text, rules = _redact_text(value, policy.placeholder)
        out.extend(Redaction(path, rule) for rule in rules)
        return text
    _validate_scalar(value, path)
    return value


def _redact_text(text: str, placeholder: str) -> tuple[str, tuple[str, ...]]:
    def replace(match: re.Match[str]) -> str:
        if match.group("value") == placeholder:  # already redacted by an earlier rule
            return match.group(0)
        return (match.groupdict().get("keep") or "") + placeholder

    fired: list[str] = []
    for rule, pattern in _TEXT_RULES:
        redacted = pattern.sub(replace, text)
        if redacted != text:
            fired.append(rule)
            text = redacted
    return text, tuple(fired)


def _validate_json(value: object, path: str, depth: int, max_depth: int) -> None:
    """Check a value that is about to be replaced, so malformed input is refused wherever it sits."""
    if isinstance(value, (Mapping, list)):
        if depth >= max_depth:
            raise LogRedactError(f"record nests deeper than {max_depth} levels at {path}")
        if isinstance(value, Mapping):
            if not all(isinstance(key, str) for key in value):
                raise LogRedactError(f"object keys must be strings at {path}")
            items = [(f"{path}/{_escape_pointer(key)}", child) for key, child in value.items()]
        else:
            items = [(f"{path}/{index}", child) for index, child in enumerate(value)]
        for child_path, child in items:
            _validate_json(child, child_path, depth + 1, max_depth)
    elif not isinstance(value, str):
        _validate_scalar(value, path)


def _validate_scalar(value: object, path: str) -> None:
    if value is None or isinstance(value, (bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise LogRedactError(f"non-finite number at {path or '/'}")
        return
    raise LogRedactError(f"unsupported value of type {type(value).__name__} at {path or '/'}")


def _escape_pointer(key: str) -> str:
    return key.replace("~", "~0").replace("/", "~1")


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise LogRedactError(f"duplicate key in JSON object: {key!r}")
        result[key] = value
    return result


def _reject_constant(name: str) -> object:
    raise LogRedactError(f"non-finite number in JSON: {name}")
