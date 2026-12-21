"""Redact credentials from structured bot bridge logs and trace outputs.

The bot bridge relays work between a public repo and a private repo, and its
logs and traces must never carry the credentials it handles. This module
offers three entry points:

- ``redact_text(text)`` rewrites free-form log or trace text, masking bearer
  tokens, ``Authorization`` header values, secret-named query parameters and
  ``key=value`` / ``"key": "value"`` assignments, passwords embedded in URLs,
  and well-known token shapes;
- ``redact_structure(value)`` walks JSON-like data (mappings, lists, tuples,
  strings, numbers, booleans and ``None``), replacing string values stored
  under secret-named keys and running every other string through
  ``redact_text``;
- ``redact_log_record(record)`` and ``redact_trace_lines(lines)`` are typed
  conveniences for a single structured log record and for trace output lines.

Inputs are never mutated. Unsupported types raise ``TypeError`` and cyclic
structures raise ``ValueError``. Only the Python standard library is used and
results are fully deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from urllib.parse import unquote

__all__ = [
    "REDACTED",
    "is_secret_key",
    "redact_log_record",
    "redact_structure",
    "redact_text",
    "redact_trace_lines",
]

REDACTED = "[REDACTED]"

# Fragments of a compacted (lower-cased, alphanumeric-only) key name that mark it as secret.
_SECRET_NAME_FRAGMENTS = (
    "accesskey",
    "apikey",
    "authorization",
    "clientsecret",
    "credential",
    "passwd",
    "password",
    "privatekey",
    "secret",
    "signature",
    "token",
)
# Compacted key names that are secret only as a whole word (too short to match as fragments).
_SECRET_NAMES = frozenset({"auth", "cookie", "key", "pwd", "sig"})
# Compacted suffixes that describe a secret without holding one (``max_tokens``, ``token_type``).
_NON_SECRET_SUFFIXES = ("count", "expiry", "limit", "tokens", "ttl", "type")

_AUTH_HEADER = re.compile(
    r"\b(?P<key>(?:proxy-)?authorization)(?P<sep>[\"']?\s*[:=]\s*[\"']?)"
    r"(?:(?P<scheme>[A-Za-z]+)\s+)?(?P<value>[^\s\"',;]+)",
    re.IGNORECASE,
)
_BEARER = re.compile(r"\b(?P<scheme>bearer)\s+(?P<value>[A-Za-z0-9\-._~+/]+=*)", re.IGNORECASE)
_URL_PASSWORD = re.compile(r"\b(?P<prefix>[a-z][a-z0-9+.-]*://[^\s/:@]+:)(?P<value>[^\s/@]+)@", re.IGNORECASE)
_QUERY_PARAM = re.compile(r"(?P<prefix>[?&;])(?P<key>[^=&#;\s]+)=(?P<value>[^&#;\s\"'<>]*)")
_ASSIGNMENT = re.compile(
    r"(?<![\w.-])(?P<quote>[\"']?)(?P<key>[A-Za-z_][\w.-]*)(?P=quote)(?P<sep>\s*[:=]\s*)"
    r"(?:\"(?P<dq>[^\"]*)\"|'(?P<sq>[^']*)'|(?P<bare>(?!" + re.escape(REDACTED) + r")[^\s\"',;&}\]]+))"
)
# Token shapes that are secret wherever they appear.
_TOKEN_SHAPES = (
    re.compile(r"\bgh[oprsu]_[A-Za-z0-9]{36,}\b"),  # code forge tokens
    re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),  # cloud access key ids
    re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,}\b"),  # chat workspace tokens
    re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b"),  # JSON web tokens
)


def is_secret_key(key: str) -> bool:
    """Return whether a key or parameter name marks its value as a credential."""
    if not isinstance(key, str):
        raise TypeError(f"key must be a str, got {type(key).__name__}")
    compact = re.sub(r"[^a-z0-9]", "", unquote(key).lower())
    if not compact or compact.endswith(_NON_SECRET_SUFFIXES):
        return False
    return compact in _SECRET_NAMES or any(fragment in compact for fragment in _SECRET_NAME_FRAGMENTS)


def redact_text(text: str) -> str:
    """Return ``text`` with every recognised credential replaced by ``REDACTED``."""
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    text = _AUTH_HEADER.sub(_redact_auth_header, text)
    text = _BEARER.sub(lambda m: f"{m['scheme']} {REDACTED}", text)
    text = _URL_PASSWORD.sub(lambda m: f"{m['prefix']}{REDACTED}@", text)
    text = _QUERY_PARAM.sub(_redact_query_param, text)
    text = _ASSIGNMENT.sub(_redact_assignment, text)
    for shape in _TOKEN_SHAPES:
        text = shape.sub(REDACTED, text)
    return text


def redact_structure(value: object) -> object:
    """Return a redacted deep copy of JSON-like ``value``.

    Mappings become ``dict`` and keep their key order; lists and tuples keep
    their type. Mapping keys must be strings.
    """
    return _redact(value, set())


def redact_log_record(record: Mapping[str, object]) -> dict[str, object]:
    """Return a redacted copy of one structured log record."""
    if not isinstance(record, Mapping):
        raise TypeError(f"record must be a mapping, got {type(record).__name__}")
    return {key: _redact_entry(key, item, {id(record)}) for key, item in record.items()}


def redact_trace_lines(lines: Iterable[str]) -> list[str]:
    """Return trace output lines with credentials redacted, one result per input line."""
    if isinstance(lines, str) or not isinstance(lines, Iterable):
        raise TypeError("lines must be an iterable of str, not a single str")
    return [redact_text(line) for line in lines]


def _redact(value: object, active: set[int]) -> object:
    if value is None or isinstance(value, (str, int, float, bool)):
        return redact_text(value) if isinstance(value, str) else value
    if not isinstance(value, (Mapping, list, tuple)):
        raise TypeError(f"unsupported value type: {type(value).__name__}")
    if id(value) in active:
        raise ValueError("cannot redact a cyclic structure")
    active.add(id(value))
    try:
        if isinstance(value, Mapping):
            return {key: _redact_entry(key, item, active) for key, item in value.items()}
        items = [_redact(item, active) for item in value]
        return tuple(items) if isinstance(value, tuple) else items
    finally:
        active.discard(id(value))


def _redact_entry(key: object, item: object, active: set[int]) -> object:
    if not isinstance(key, str):
        raise TypeError(f"mapping keys must be str, got {type(key).__name__}")
    if isinstance(item, str) and item and is_secret_key(key):
        return REDACTED
    return _redact(item, active)


def _redact_auth_header(match: re.Match[str]) -> str:
    scheme = f"{match['scheme']} " if match["scheme"] else ""
    return f"{match['key']}{match['sep']}{scheme}{REDACTED}"


def _redact_query_param(match: re.Match[str]) -> str:
    if not match["value"] or not is_secret_key(match["key"]):
        return match[0]
    return f"{match['prefix']}{match['key']}={REDACTED}"


def _redact_assignment(match: re.Match[str]) -> str:
    key = match["key"]
    value = next(group for group in (match["dq"], match["sq"], match["bare"]) if group is not None)
    # Authorization values are handled by _AUTH_HEADER, which keeps the scheme visible.
    if not value or value == REDACTED or not is_secret_key(key) or "authorization" in key.lower():
        return match[0]
    quote = '"' if match["dq"] is not None else "'" if match["sq"] is not None else ""
    return f"{match['quote']}{key}{match['quote']}{match['sep']}{quote}{REDACTED}{quote}"
