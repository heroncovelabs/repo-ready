"""Deterministic redaction of secrets in structured JSON log records (variant d30b-248).

Bearer tokens, API keys, e-mail addresses and ``key=value`` credentials are
masked inside string values, and the whole value of any sensitive key (such as
``password`` or ``authorization``) is replaced. Records are validated strictly:
only JSON-compatible values are accepted, and output keys are always sorted so
the same input yields byte-identical output.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

DEFAULT_PLACEHOLDER = "[REDACTED]"
MAX_DEPTH = 64

DEFAULT_SENSITIVE_KEYS: frozenset[str] = frozenset(
    {
        "accesstoken",
        "apikey",
        "authorization",
        "clientsecret",
        "cookie",
        "credential",
        "credentials",
        "passwd",
        "password",
        "privatekey",
        "refreshtoken",
        "secret",
        "setcookie",
        "token",
    }
)

_KEY_NAME_RE = re.compile(r"[A-Za-z0-9_-]{1,64}")
_PLACEHOLDER_RE = re.compile(r"[A-Za-z0-9_*<>\[\]-]{1,64}")


class LogRedactError(ValueError):
    """Raised when a record, line or option is malformed."""


# Each pattern's ``s`` group is the secret that gets replaced. Order matters:
# URL credentials are masked before the e-mail rule could match their
# ``password@host`` tail.
_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("url_credentials", re.compile(r"(?<=://)(?P<s>[^\s/:@]+:[^\s/@]+)(?=@)")),
    ("bearer_token", re.compile(r"(?i)\bbearer\s+(?P<s>[A-Za-z0-9\-._~+/]+=*)")),
    ("aws_access_key", re.compile(r"\b(?P<s>(?:AKIA|ASIA)[0-9A-Z]{16})\b")),
    ("github_token", re.compile(r"\b(?P<s>gh[pousr]_[A-Za-z0-9]{36,})\b")),
    ("secret_key", re.compile(r"\b(?P<s>sk-[A-Za-z0-9_-]{20,})")),
    (
        "credential_assignment",
        re.compile(
            r"(?i)\b(?:password|passwd|pwd|secret|token|api[_-]?key)\s*[=:]\s*(?P<s>[^\s,;&\"']+)"
        ),
    ),
    (
        "email",
        re.compile(r"(?P<s>[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,})"),
    ),
)

SENSITIVE_KEY_RULE = "sensitive_key"
RULE_NAMES: tuple[str, ...] = tuple(name for name, _ in _RULES) + (SENSITIVE_KEY_RULE,)


@dataclass(frozen=True, order=True)
class Redaction:
    """One rule applied at a JSON Pointer ``path``, ``count`` times."""

    path: str
    rule: str
    count: int


@dataclass(frozen=True)
class RedactionResult:
    """A redacted record plus the redactions applied, sorted by path and rule."""

    record: dict[str, Any]
    redactions: tuple[Redaction, ...]

    @property
    def redacted(self) -> bool:
        return bool(self.redactions)


def _normalize_key(key: str) -> str:
    return key.lower().replace("_", "").replace("-", "")


def _validate_placeholder(placeholder: object) -> str:
    if not isinstance(placeholder, str) or not _PLACEHOLDER_RE.fullmatch(placeholder):
        raise LogRedactError(
            f"placeholder must be 1-64 characters from [A-Za-z0-9_*<>[]-], got {placeholder!r}"
        )
    return placeholder


def _resolve_sensitive_keys(extra: Iterable[str] | None) -> frozenset[str]:
    if extra is None:
        return DEFAULT_SENSITIVE_KEYS
    if isinstance(extra, (str, bytes)) or not isinstance(extra, Iterable):
        raise LogRedactError("sensitive_keys must be an iterable of key names")
    names = set(DEFAULT_SENSITIVE_KEYS)
    for key in extra:
        if not isinstance(key, str) or not _KEY_NAME_RE.fullmatch(key):
            raise LogRedactError(f"invalid sensitive key name: {key!r}")
        names.add(_normalize_key(key))
    return frozenset(names)


def _pointer(path: str, token: str | int) -> str:
    escaped = str(token).replace("~", "~0").replace("/", "~1")
    return f"{path}/{escaped}"


class _Redactor:
    def __init__(self, placeholder: str, sensitive_keys: frozenset[str]) -> None:
        self._placeholder = placeholder
        self._sensitive_keys = sensitive_keys
        self.redactions: list[Redaction] = []

    def value(self, value: object, path: str, depth: int) -> Any:
        if value is None or isinstance(value, bool) or isinstance(value, int):
            return value
        if isinstance(value, float):
            if not math.isfinite(value):
                raise LogRedactError(f"non-finite number at {path or '/'}")
            return value
        if isinstance(value, str):
            return self.string(value, path)
        if isinstance(value, Mapping):
            return self.mapping(value, path, depth + 1)
        if isinstance(value, list):
            self._check_depth(path, depth + 1)
            return [self.value(item, _pointer(path, i), depth + 1) for i, item in enumerate(value)]
        raise LogRedactError(
            f"unsupported value of type {type(value).__name__} at {path or '/'}"
        )

    def mapping(self, mapping: Mapping[Any, Any], path: str, depth: int) -> dict[str, Any]:
        self._check_depth(path, depth)
        for key in mapping:
            if not isinstance(key, str):
                raise LogRedactError(f"non-string key {key!r} at {path or '/'}")
        result: dict[str, Any] = {}
        for key in sorted(mapping):
            child = _pointer(path, key)
            if _normalize_key(key) in self._sensitive_keys:
                # Validate the hidden value too, so malformed input never slips
                # through, but drop the findings recorded inside it.
                mark = len(self.redactions)
                self.value(mapping[key], child, depth)
                del self.redactions[mark:]
                result[key] = self._placeholder
                self.redactions.append(Redaction(child, SENSITIVE_KEY_RULE, 1))
            else:
                result[key] = self.value(mapping[key], child, depth)
        return result

    def string(self, text: str, path: str) -> str:
        for name, pattern in _RULES:
            count = 0

            def mask(match: re.Match[str]) -> str:
                nonlocal count
                if match["s"] == self._placeholder:
                    return match[0]  # already redacted: keeps output idempotent
                count += 1
                start, end = match.span("s")
                whole = match[0]
                offset = match.start()
                return whole[: start - offset] + self._placeholder + whole[end - offset :]

            text = pattern.sub(mask, text)
            if count:
                self.redactions.append(Redaction(path, name, count))
        return text

    @staticmethod
    def _check_depth(path: str, depth: int) -> None:
        if depth > MAX_DEPTH:
            raise LogRedactError(f"record nested deeper than {MAX_DEPTH} levels at {path or '/'}")


def redact_text(text: str, *, placeholder: str = DEFAULT_PLACEHOLDER) -> str:
    """Mask secret patterns inside a single string."""
    if not isinstance(text, str):
        raise LogRedactError(f"text must be a str, got {type(text).__name__}")
    redactor = _Redactor(_validate_placeholder(placeholder), DEFAULT_SENSITIVE_KEYS)
    return redactor.string(text, "")


def redact_record(
    record: Mapping[str, Any],
    *,
    placeholder: str = DEFAULT_PLACEHOLDER,
    sensitive_keys: Iterable[str] | None = None,
) -> RedactionResult:
    """Return a redacted copy of ``record``; the input is never mutated.

    ``sensitive_keys`` adds key names (matched case-insensitively, ignoring
    ``-`` and ``_``) whose whole value is replaced by ``placeholder``.
    """
    if not isinstance(record, Mapping):
        raise LogRedactError(f"record must be a JSON object, got {type(record).__name__}")
    redactor = _Redactor(_validate_placeholder(placeholder), _resolve_sensitive_keys(sensitive_keys))
    redacted = redactor.mapping(record, "", 1)
    return RedactionResult(redacted, tuple(sorted(redactor.redactions)))


def _reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise LogRedactError(f"duplicate key {key!r} in log line")
        result[key] = value
    return result


def _reject_constant(name: str) -> Any:
    raise LogRedactError(f"non-finite number {name} in log line")


def parse_line(line: str) -> dict[str, Any]:
    """Parse one JSON log line into a record, rejecting anything ambiguous."""
    if not isinstance(line, str):
        raise LogRedactError(f"line must be a str, got {type(line).__name__}")
    if not line.strip():
        raise LogRedactError("log line is empty")
    if "\n" in line or "\r" in line:
        raise LogRedactError("log line must not contain line breaks")
    try:
        record = json.loads(
            line, object_pairs_hook=_reject_duplicates, parse_constant=_reject_constant
        )
    except json.JSONDecodeError as exc:
        raise LogRedactError(f"malformed JSON log line: {exc.msg}") from None
    except RecursionError:
        raise LogRedactError(f"record nested deeper than {MAX_DEPTH} levels") from None
    if not isinstance(record, dict):
        raise LogRedactError("log line must hold a JSON object")
    return record


def redact_line(
    line: str,
    *,
    placeholder: str = DEFAULT_PLACEHOLDER,
    sensitive_keys: Iterable[str] | None = None,
) -> str:
    """Redact one JSON log line and return it as canonical, key-sorted JSON."""
    result = redact_record(parse_line(line), placeholder=placeholder, sensitive_keys=sensitive_keys)
    return json.dumps(result.record, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def redact_lines(
    lines: Iterable[str],
    *,
    placeholder: str = DEFAULT_PLACEHOLDER,
    sensitive_keys: Iterable[str] | None = None,
) -> list[str]:
    """Redact JSON log lines in order; errors name the 1-based line number."""
    if isinstance(lines, (str, bytes)) or not isinstance(lines, Iterable):
        raise LogRedactError("lines must be an iterable of str")
    output: list[str] = []
    for number, line in enumerate(lines, start=1):
        try:
            output.append(
                redact_line(line, placeholder=placeholder, sensitive_keys=sensitive_keys)
            )
        except LogRedactError as exc:
            raise LogRedactError(f"line {number}: {exc}") from None
    return output
