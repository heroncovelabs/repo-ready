"""Redact secrets from structured JSON log records (variant d30b-178).

Two layers of redaction are applied to every record:

- values stored under a sensitive key (``password``, ``authorization``,
  ``api_key``, ...) are replaced wholesale, whatever their JSON type;
- string values anywhere in the record are scanned for bearer tokens, well
  known API key formats, credentials embedded in URLs, ``key=value``
  credential assignments and email addresses, and each match is replaced.

Records are walked in sorted key order and the output object is rebuilt in
that order, so equal inputs always produce identical results.  Redaction is
idempotent: running it over its own output changes nothing.  Inputs that are
not strict JSON objects (non-string keys, tuples, NaN, duplicate keys, ...)
raise ``LogRedactError``, whose message never echoes record contents.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

JSONValue = None | bool | int | float | str | list["JSONValue"] | dict[str, "JSONValue"]

DEFAULT_PLACEHOLDER = "[REDACTED]"
DEFAULT_MAX_DEPTH = 32
MAX_DEPTH_LIMIT = 1000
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

_KEY_NAME = re.compile(r"[a-z0-9_]+")

_URL_CREDENTIALS = re.compile(r"(?P<keep>[A-Za-z][A-Za-z0-9+.\-]*://)[^\s/@:]+:[^\s/@]+@")
_BEARER = re.compile(r"(?P<keep>\bBearer\s+)[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE)
_API_KEYS = re.compile(
    r"\bAKIA[0-9A-Z]{16}\b"
    r"|\bgh[pousr]_[A-Za-z0-9]{36}\b"
    r"|\b(?:sk|pk|rk)_(?:live|test)_[A-Za-z0-9]{16,}\b"
    r"|\bxox[abprs]-[A-Za-z0-9\-]{10,}"
)
_ASSIGNMENT = re.compile(
    r"(?P<keep>\b(?:password|passwd|pwd|secret|token|api[_\-]?key)\s*[=:]\s*)[^\s,;&\"']+",
    re.IGNORECASE,
)
_EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[A-Za-z]{2,}")


class LogRedactError(ValueError):
    """Raised when a record or policy is malformed."""


def _normalize_key(key: str) -> str:
    return key.strip().lower().replace("-", "_")


@dataclass(frozen=True)
class RedactionPolicy:
    """What to redact and how.

    ``sensitive_keys`` are matched case-insensitively with ``-`` treated as
    ``_``; ``placeholder`` replaces every redacted value or match;
    ``max_depth`` bounds container nesting (the top-level object is depth 1).
    """

    sensitive_keys: tuple[str, ...] = DEFAULT_SENSITIVE_KEYS
    placeholder: str = DEFAULT_PLACEHOLDER
    max_depth: int = DEFAULT_MAX_DEPTH
    _normalized_keys: frozenset[str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.sensitive_keys, tuple):
            raise LogRedactError("sensitive_keys must be a tuple of strings")
        normalized = set()
        for key in self.sensitive_keys:
            if not isinstance(key, str):
                raise LogRedactError("sensitive_keys must be a tuple of strings")
            # Validated before stripping so padded keys such as "token\n" are refused.
            name = key.lower().replace("-", "_")
            if _KEY_NAME.fullmatch(name) is None:
                raise LogRedactError("sensitive key must be letters, digits, '_' or '-'")
            normalized.add(name)
        if not isinstance(self.placeholder, str) or not self.placeholder.strip():
            raise LogRedactError("placeholder must be a non-blank string")
        if not self.placeholder.isprintable():
            raise LogRedactError("placeholder must be printable")
        # A non-printable marker cannot occur in the placeholder, so any match shows up.
        if _scrub_text(self.placeholder, "\0") != self.placeholder:
            raise LogRedactError("placeholder must not itself look like a secret")
        if isinstance(self.max_depth, bool) or not isinstance(self.max_depth, int):
            raise LogRedactError("max_depth must be an integer")
        if not 1 <= self.max_depth <= MAX_DEPTH_LIMIT:
            raise LogRedactError(f"max_depth must be between 1 and {MAX_DEPTH_LIMIT}")
        object.__setattr__(self, "_normalized_keys", frozenset(normalized))

    def is_sensitive(self, key: str) -> bool:
        return _normalize_key(key) in self._normalized_keys


@dataclass(frozen=True)
class RedactionResult:
    """A redacted copy of a record.

    ``redacted_paths`` lists the RFC 6901 JSON Pointer of every value that was
    changed, in traversal order (sorted keys, then list index).
    """

    record: dict[str, JSONValue]
    redacted_paths: tuple[str, ...]

    @property
    def redacted(self) -> bool:
        return bool(self.redacted_paths)


def _keep_prefix(placeholder: str) -> Callable[[re.Match[str]], str]:
    return lambda match: match.group("keep") + placeholder


def _scrub_text(text: str, placeholder: str) -> str:
    text = _URL_CREDENTIALS.sub(_keep_prefix(placeholder + "@"), text)
    text = _BEARER.sub(_keep_prefix(placeholder), text)
    text = _API_KEYS.sub(placeholder, text)
    text = _ASSIGNMENT.sub(_keep_prefix(placeholder), text)
    return _EMAIL.sub(placeholder, text)


def _pointer(parent: str, token: str | int) -> str:
    return f"{parent}/{str(token).replace('~', '~0').replace('/', '~1')}"


def _validate(value: object, depth: int, max_depth: int) -> None:
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise LogRedactError("record contains a non-finite number")
        return
    if isinstance(value, (dict, list)):
        if depth > max_depth:
            raise LogRedactError(f"record nesting exceeds max_depth {max_depth}")
        if isinstance(value, dict):
            for key, item in value.items():
                if not isinstance(key, str):
                    raise LogRedactError("record keys must be strings")
                _validate(item, depth + 1, max_depth)
        else:
            for item in value:
                _validate(item, depth + 1, max_depth)
        return
    raise LogRedactError(f"record contains unsupported type {type(value).__name__}")


def _redact(value: JSONValue, path: str, policy: RedactionPolicy, changed: list[str]) -> JSONValue:
    if isinstance(value, dict):
        out: dict[str, JSONValue] = {}
        for key in sorted(value):
            item = value[key]
            child = _pointer(path, key)
            if policy.is_sensitive(key):
                if item != policy.placeholder:
                    changed.append(child)
                out[key] = policy.placeholder
            else:
                out[key] = _redact(item, child, policy, changed)
        return out
    if isinstance(value, list):
        return [_redact(item, _pointer(path, i), policy, changed) for i, item in enumerate(value)]
    if isinstance(value, str):
        scrubbed = _scrub_text(value, policy.placeholder)
        if scrubbed != value:
            changed.append(path)
        return scrubbed
    return value


def redact_record(
    record: Mapping[str, JSONValue], policy: RedactionPolicy | None = None
) -> RedactionResult:
    """Return a redacted copy of ``record``; the input is never modified."""
    policy = policy if policy is not None else RedactionPolicy()
    if not isinstance(record, dict):
        raise LogRedactError("record must be a JSON object (dict)")
    _validate(record, 1, policy.max_depth)
    changed: list[str] = []
    redacted = _redact(record, "", policy, changed)
    assert isinstance(redacted, dict)
    return RedactionResult(redacted, tuple(changed))


def _reject_duplicates(pairs: list[tuple[str, JSONValue]]) -> dict[str, JSONValue]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise LogRedactError("log line contains duplicate keys")
    return result


def _reject_constant(_name: str) -> JSONValue:
    raise LogRedactError("log line contains a non-finite number")


def redact_json_line(line: str, policy: RedactionPolicy | None = None) -> str:
    """Redact one JSON log line and return it as compact, key-sorted JSON.

    ``line`` must hold exactly one JSON object with no line breaks.
    """
    if not isinstance(line, str):
        raise LogRedactError("log line must be a string")
    if not line.strip():
        raise LogRedactError("log line is empty")
    if "\n" in line or "\r" in line:
        raise LogRedactError("log line must not contain line breaks")
    try:
        record = json.loads(
            line, object_pairs_hook=_reject_duplicates, parse_constant=_reject_constant
        )
    except json.JSONDecodeError:
        raise LogRedactError("log line is not valid JSON") from None
    except RecursionError:
        raise LogRedactError("log line is nested too deeply") from None
    if not isinstance(record, dict):
        raise LogRedactError("log line must be a JSON object")
    result = redact_record(record, policy)
    return json.dumps(result.record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def redact_json_lines(lines: list[str], policy: RedactionPolicy | None = None) -> list[str]:
    """Redact each line of a JSON Lines log, preserving line order."""
    if not isinstance(lines, list):
        raise LogRedactError("lines must be a list of strings")
    policy = policy if policy is not None else RedactionPolicy()
    out = []
    for number, line in enumerate(lines, start=1):
        try:
            out.append(redact_json_line(line, policy))
        except LogRedactError as exc:
            raise LogRedactError(f"line {number}: {exc}") from None
    return out
