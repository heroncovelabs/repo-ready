"""Redact secrets from structured JSON log records (variant d30b-218).

``redact_record`` walks a JSON-compatible log record and returns a redacted
copy together with a description of every redaction made:

- the whole value under a sensitive key (``password``, ``authorization``,
  ``api_key``, ...) is replaced, whatever its type;
- inside every other string value, URL credentials (``scheme://user:pass@``),
  bearer tokens, well-known API key formats, ``key=value`` credential
  assignments, and email addresses are replaced in place.

Only values are rewritten; keys are preserved.  The output record has its keys
sorted, and redactions are listed in traversal order (sorted keys, ascending
list indexes, then ``KINDS`` order), so the same input always produces an
identical ``RedactionResult``.  Redacting an already redacted record finds
nothing new.  ``redact_json_line`` does the same for one serialized JSON log
line.  Invalid input raises ``LogRedactError`` whose message never includes
record values.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any, Union

JSONValue = Union[None, bool, int, float, str, list["JSONValue"], dict[str, "JSONValue"]]

DEFAULT_PLACEHOLDER = "[REDACTED]"
MAX_DEPTH = 64
MAX_PLACEHOLDER_LENGTH = 64

SENSITIVE_KEYS = frozenset(
    {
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
    }
)

KINDS = ("sensitive_key", "url_credentials", "bearer_token", "api_key", "credential", "email")

# Each pattern marks the part to replace with a ``secret`` group, so the
# surrounding context (``Bearer``, ``password=``, ``://`` ...) stays readable.
_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("url_credentials", re.compile(r"://(?P<secret>[^\s/:@]+:[^\s/@]+)@")),
    ("bearer_token", re.compile(r"(?i)\bbearer\s+(?P<secret>[A-Za-z0-9\-._~+/]{8,}=*)")),
    (
        "api_key",
        re.compile(
            r"\b(?P<secret>(?:AKIA|ASIA)[A-Z0-9]{16}"
            r"|gh[pousr]_[A-Za-z0-9]{36,}"
            r"|(?:sk|pk|rk)_(?:live|test)_[A-Za-z0-9]{16,}"
            r"|xox[abprs]-[A-Za-z0-9-]{10,})\b"
        ),
    ),
    (
        "credential",
        re.compile(
            r"(?i)(?<![a-z0-9])(?:password|passwd|pwd|secret|token|api[_-]?key)"
            r"\s*[=:]\s*(?!bearer\s)(?P<secret>[^\s,;&\"']+)"
        ),
    ),
    (
        "email",
        re.compile(r"(?P<secret>[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,})\b"),
    ),
)

_PLACEHOLDER_RE = re.compile(rf"[^\x00-\x1f\x7f]{{1,{MAX_PLACEHOLDER_LENGTH}}}")


class LogRedactError(ValueError):
    """Raised when a log record, log line, or option is invalid."""


@dataclass(frozen=True)
class Redaction:
    """``count`` replacements of one ``kind`` at JSON Pointer ``path``."""

    path: str
    kind: str
    count: int


@dataclass(frozen=True)
class RedactionResult:
    """A redacted copy of a record and the redactions applied to it."""

    record: dict[str, JSONValue]
    redactions: tuple[Redaction, ...]

    @property
    def total(self) -> int:
        """Total number of replacements made."""
        return sum(r.count for r in self.redactions)

    def to_json(self) -> str:
        """Serialize the redacted record as one canonical JSON log line."""
        return json.dumps(
            self.record, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        )


def redact_record(record: dict[str, Any], *, placeholder: str = DEFAULT_PLACEHOLDER) -> RedactionResult:
    """Return a redacted copy of ``record``; the input is never modified."""
    _check_placeholder(placeholder)
    if not isinstance(record, dict):
        raise LogRedactError("record must be a JSON object")
    redactions: list[Redaction] = []
    redacted = _redact_value(record, "", 1, placeholder, redactions)
    return RedactionResult(record=redacted, redactions=tuple(redactions))


def redact_json_line(line: str, *, placeholder: str = DEFAULT_PLACEHOLDER) -> RedactionResult:
    """Parse one JSON log line holding an object and redact it.

    The line must be a single JSON object with no surrounding whitespace or
    line breaks, no duplicate keys, and no ``NaN``/``Infinity`` constants.
    """
    _check_placeholder(placeholder)
    if not isinstance(line, str):
        raise LogRedactError("line must be a string")
    if not line or line != line.strip() or "\n" in line or "\r" in line:
        raise LogRedactError("line must be one non-empty JSON object without surrounding whitespace")
    try:
        record = json.loads(line, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except (json.JSONDecodeError, RecursionError) as exc:
        raise LogRedactError("line is not valid JSON") from exc
    if not isinstance(record, dict):
        raise LogRedactError("record must be a JSON object")
    return redact_record(record, placeholder=placeholder)


def _redact_value(
    value: Any, path: str, depth: int, placeholder: str, redactions: list[Redaction]
) -> JSONValue:
    if isinstance(value, dict):
        _check_depth(depth)
        if not all(isinstance(key, str) for key in value):
            raise LogRedactError(f"object keys must be strings at {path or '/'}")
        result: dict[str, JSONValue] = {}
        for key in sorted(value):
            child = f"{path}/{_escape_pointer(key)}"
            if _is_sensitive(key):
                _validate(value[key], child, depth + 1)
                if value[key] != placeholder:
                    redactions.append(Redaction(child, "sensitive_key", 1))
                result[key] = placeholder
            else:
                result[key] = _redact_value(value[key], child, depth + 1, placeholder, redactions)
        return result
    if isinstance(value, list):
        _check_depth(depth)
        return [
            _redact_value(item, f"{path}/{index}", depth + 1, placeholder, redactions)
            for index, item in enumerate(value)
        ]
    if isinstance(value, str):
        return _redact_string(value, path, placeholder, redactions)
    _validate(value, path, depth)
    return value


def _redact_string(text: str, path: str, placeholder: str, redactions: list[Redaction]) -> str:
    for kind, pattern in _PATTERNS:
        count = 0

        def replace(match: re.Match[str]) -> str:
            nonlocal count
            if match.group("secret") == placeholder:
                return match.group(0)
            count += 1
            start = match.start("secret") - match.start()
            end = match.end("secret") - match.start()
            whole = match.group(0)
            return whole[:start] + placeholder + whole[end:]

        text = pattern.sub(replace, text)
        if count:
            redactions.append(Redaction(path, kind, count))
    return text


def _validate(value: Any, path: str, depth: int) -> None:
    """Check that ``value`` is JSON-compatible without redacting it."""
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise LogRedactError(f"non-finite number at {path}")
        return
    if isinstance(value, dict):
        _check_depth(depth)
        for key, item in value.items():
            if not isinstance(key, str):
                raise LogRedactError(f"object keys must be strings at {path}")
            _validate(item, f"{path}/{_escape_pointer(key)}", depth + 1)
        return
    if isinstance(value, list):
        _check_depth(depth)
        for index, item in enumerate(value):
            _validate(item, f"{path}/{index}", depth + 1)
        return
    raise LogRedactError(f"unsupported value type {type(value).__name__} at {path}")


def _check_depth(depth: int) -> None:
    if depth > MAX_DEPTH:
        raise LogRedactError(f"record nesting exceeds {MAX_DEPTH} levels")


def _check_placeholder(placeholder: str) -> None:
    if not isinstance(placeholder, str) or not _PLACEHOLDER_RE.fullmatch(placeholder):
        raise LogRedactError(
            f"placeholder must be 1-{MAX_PLACEHOLDER_LENGTH} characters without control characters"
        )


def _is_sensitive(key: str) -> bool:
    return key.lower().replace("-", "_") in SENSITIVE_KEYS


def _escape_pointer(key: str) -> str:
    return key.replace("~", "~0").replace("/", "~1")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise LogRedactError("duplicate key in JSON object")
        result[key] = value
    return result


def _reject_constant(name: str) -> None:
    raise LogRedactError("non-finite number in JSON line")
