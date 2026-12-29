"""Redact credentials from structured JSON log records (variant d29a-108).

Public API:

- ``redact_text(text)`` redacts secrets inside one string and returns the new string.
- ``redact_record(record)`` redacts a JSON-like mapping and returns a
  ``RedactionResult`` with the redacted record and a sorted report of hits.
- ``redact_json_line(line)`` parses one JSON object line and redacts it.

Redacted material is replaced by ``REDACTED``. The following are redacted:

- bearer tokens and ``Authorization`` header values;
- well-known API key shapes (AWS access key ids, GitHub, Slack and ``sk-`` keys);
- values of secret-named keys (``password``, ``api_key``, ``token``, ...), whatever their type;
- ``key=value`` / ``"key": "value"`` credential assignments inside strings;
- the password part of URLs such as ``https://user:pass@host``;
- email addresses;
- PEM private key blocks.

Validation: arguments must have the documented types (``TypeError`` otherwise).
Malformed content (non-string keys, non-finite floats, integers outside the
signed 64-bit range, unsupported value types, nesting deeper than
``MAX_DEPTH``, invalid JSON, non-object JSON lines) raises ``LogRedactError``.

Only the Python standard library is used. Output is deterministic: rules are
applied in a fixed order, hits are sorted by ``(path, rule)``, and ``to_json``
sorts keys.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "MAX_DEPTH",
    "REDACTED",
    "LogRedactError",
    "RedactionHit",
    "RedactionResult",
    "redact_json_line",
    "redact_record",
    "redact_text",
]

REDACTED = "[REDACTED]"
MAX_DEPTH = 32
_INT_MIN = -(2**63)
_INT_MAX = 2**63 - 1

# Compacted (lower-case, alphanumeric-only) key fragments that mark a key as secret.
_SECRET_KEY_FRAGMENTS = (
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

_BEARER = re.compile(r"\bBearer\s+[A-Za-z0-9._~+/-]+=*", re.IGNORECASE)
_AUTH_HEADER = re.compile(
    r"(?P<prefix>\bauthorization[\"']?\s*[:=]\s*[\"']?)(?:(?:basic|digest|token)\s+)?[^\s\"',;]+",
    re.IGNORECASE,
)
_PRIVATE_KEY_BLOCK = re.compile(
    r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----.*?(?:-----END (?:[A-Z0-9]+ )*PRIVATE KEY-----|\Z)",
    re.DOTALL,
)
_KEY_SHAPES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("aws-access-key-id", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("github-token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("slack-token", re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,}")),
    ("api-key-sk", re.compile(r"\bsk-[A-Za-z0-9_-]{16,}")),
)
_CREDENTIAL_ASSIGNMENT = re.compile(
    r"(?P<prefix>[\w-]*(?:api[_-]?key|access[_-]?token|auth[_-]?token|client[_-]?secret|"
    r"secret|passwd|password|pwd|token)[\w-]*[\"']?\s*[:=]\s*[\"']?)"
    r"(?P<value>[^\s\"',;&]+)",
    re.IGNORECASE,
)
_URL_PASSWORD = re.compile(r"(?P<prefix>\b[a-z][a-z0-9+.-]*://[^\s/:@]+:)[^\s/@]+@", re.IGNORECASE)
_EMAIL = re.compile(r"(?<![\w.+%-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b")


class LogRedactError(ValueError):
    """Raised when a log record or JSON line has malformed or unsupported content."""


@dataclass(frozen=True, slots=True)
class RedactionHit:
    """Number of redactions of one ``rule`` at one JSON-pointer-style ``path``."""

    path: str
    rule: str
    count: int

    def __post_init__(self) -> None:
        _check_str(self.path, "path")
        _check_str(self.rule, "rule")
        if type(self.count) is not int or self.count < 1:
            raise LogRedactError("count must be a positive int")


@dataclass(frozen=True, slots=True)
class RedactionResult:
    """A redacted record plus the sorted report of what was redacted."""

    record: dict[str, Any]
    hits: tuple[RedactionHit, ...] = field(default=())

    @property
    def redacted(self) -> bool:
        """True when at least one redaction happened."""
        return bool(self.hits)

    def to_json(self) -> str:
        """Serialize the redacted record as compact JSON with sorted keys."""
        return json.dumps(self.record, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _check_str(value: object, name: str) -> None:
    if type(value) is not str:
        raise TypeError(f"{name} must be str, not {type(value).__name__}")


def redact_text(text: str) -> str:
    """Return ``text`` with all credential patterns replaced by ``REDACTED``."""
    _check_str(text, "text")
    return _apply_text_rules(text)[0]


def _apply_text_rules(text: str) -> tuple[str, list[tuple[str, int]]]:
    """Apply every text rule in fixed order; return the new text and ``(rule, count)`` pairs."""
    counts: list[tuple[str, int]] = []

    def sub(rule: str, pattern: re.Pattern[str], repl: Any, value: str) -> str:
        new, n = pattern.subn(repl, value)
        if n:
            counts.append((rule, n))
        return new

    out = sub("bearer-token", _BEARER, "Bearer " + REDACTED, text)
    out = sub("authorization-header", _AUTH_HEADER, lambda m: m.group("prefix") + REDACTED, out)
    out = sub("private-key", _PRIVATE_KEY_BLOCK, REDACTED, out)
    for rule, pattern in _KEY_SHAPES:
        out = sub(rule, pattern, REDACTED, out)
    out = sub("credential-assignment", _CREDENTIAL_ASSIGNMENT, lambda m: m.group("prefix") + REDACTED, out)
    out = sub("url-password", _URL_PASSWORD, lambda m: m.group("prefix") + REDACTED + "@", out)
    out = sub("email", _EMAIL, REDACTED, out)
    return out, counts


def _is_secret_key(key: str) -> bool:
    compact = re.sub(r"[^a-z0-9]", "", key.lower())
    return any(fragment in compact for fragment in _SECRET_KEY_FRAGMENTS)


def _escape_pointer(key: str) -> str:
    return key.replace("~", "~0").replace("/", "~1")


def redact_record(record: Mapping[str, Any]) -> RedactionResult:
    """Redact a JSON-like mapping without modifying the input.

    Values under secret-named keys are replaced by ``REDACTED`` (``None`` stays
    ``None``). Other strings, including keys nested in lists and objects, go
    through the text rules. Key order of the input is kept in the output.
    """
    if not isinstance(record, Mapping):
        raise TypeError(f"record must be a Mapping, not {type(record).__name__}")
    hits: dict[tuple[str, str], int] = {}
    cleaned = _redact_mapping(record, "", False, 0, hits)
    report = tuple(RedactionHit(path, rule, count) for (path, rule), count in sorted(hits.items()))
    return RedactionResult(record=cleaned, hits=report)


def _record_hit(hits: dict[tuple[str, str], int], path: str, rule: str, count: int = 1) -> None:
    hits[(path, rule)] = hits.get((path, rule), 0) + count


def _validate_key(key: object, path: str) -> str:
    if type(key) is not str:
        raise LogRedactError(f"object key at {path or '/'} must be str, not {type(key).__name__}")
    return key


def _redact_mapping(
    mapping: Mapping[Any, Any], path: str, force: bool, depth: int, hits: dict[tuple[str, str], int]
) -> dict[str, Any]:
    if depth > MAX_DEPTH:
        raise LogRedactError(f"nesting deeper than {MAX_DEPTH} levels")
    out: dict[str, Any] = {}
    for raw_key, value in mapping.items():
        key = _validate_key(raw_key, path)
        child_path = f"{path}/{_escape_pointer(key)}"
        out[key] = _redact_node(value, child_path, force or _is_secret_key(key), depth + 1, hits)
    return out


def _redact_node(
    value: Any, path: str, force: bool, depth: int, hits: dict[tuple[str, str], int]
) -> Any:
    if value is None:
        return None
    if isinstance(value, Mapping):
        return _redact_mapping(value, path, force, depth, hits)
    if isinstance(value, (list, tuple)):
        if depth > MAX_DEPTH:
            raise LogRedactError(f"nesting deeper than {MAX_DEPTH} levels")
        return [
            _redact_node(item, f"{path}/{index}", force, depth + 1, hits)
            for index, item in enumerate(value)
        ]
    _check_scalar(value, path)
    if force:
        _record_hit(hits, path, "sensitive-key")
        return REDACTED
    if type(value) is str:
        new, counts = _apply_text_rules(value)
        for rule, count in counts:
            _record_hit(hits, path, rule, count)
        return new
    return value


def _check_scalar(value: Any, path: str) -> None:
    if isinstance(value, bool):
        return
    if isinstance(value, int):
        if not _INT_MIN <= value <= _INT_MAX:
            raise LogRedactError(f"integer at {path or '/'} is outside the signed 64-bit range")
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise LogRedactError(f"non-finite float at {path or '/'}")
        return
    if isinstance(value, str):
        return
    raise LogRedactError(f"unsupported value type {type(value).__name__} at {path or '/'}")


def _reject_constant(name: str) -> Any:
    raise LogRedactError(f"non-standard JSON constant {name} is not allowed")


def _reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise LogRedactError(f"duplicate object key {key!r}")
        result[key] = value
    return result


def redact_json_line(line: str) -> RedactionResult:
    """Parse one JSON object from ``line`` and redact it with ``redact_record``."""
    _check_str(line, "line")
    try:
        parsed = json.loads(
            line,
            object_pairs_hook=_reject_duplicates,
            parse_constant=_reject_constant,
        )
    except LogRedactError:
        raise
    except (ValueError, RecursionError) as exc:
        raise LogRedactError(f"invalid JSON line: {exc}") from exc
    if not isinstance(parsed, dict):
        raise LogRedactError(f"JSON line must hold an object, not {type(parsed).__name__}")
    return redact_record(parsed)
