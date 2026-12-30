"""Redact credentials from structured JSON log records (variant d30a-038).

Public API:

- ``redact_text(text)`` redacts secrets inside one string.
- ``redact_log_record(record)`` walks a JSON-like mapping and returns a
  ``RedactedRecord`` with the redacted copy and sorted ``RedactionFinding``s.
- ``redact_json_line(line)`` parses one JSON object line, redacts it and
  returns the redacted JSON text.

Redacted material: bearer tokens, credentials embedded in URLs, private key
blocks, well-known token shapes (AWS, GitHub, Slack, ``sk-`` keys), email
addresses, ``key=value`` / ``key: value`` assignments to secret-named keys, and
values stored under secret-named keys in structured records. Every redacted
value becomes ``REDACTED``.

Input is validated strictly: wrong types raise ``TypeError``; malformed,
non-finite, or over-nested content raises ``LogRedactError`` (a ``ValueError``).
Only the Python standard library is used and results are deterministic.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = [
    "MAX_DEPTH",
    "REDACTED",
    "LogRedactError",
    "RedactedRecord",
    "RedactionFinding",
    "redact_json_line",
    "redact_log_record",
    "redact_text",
]

REDACTED = "[REDACTED]"
MAX_DEPTH = 32  # maximum number of nested containers in a record

_SECRET_KEY_SUFFIXES = (
    "accesskey",
    "apikey",
    "authorization",
    "password",
    "passwd",
    "privatekey",
    "secret",
    "token",
)
_SECRET_KEY_RULE = "secret-key"

_Replacer = Callable[["re.Match[str]"], "str | None"]


class LogRedactError(ValueError):
    """Raised when a log record or JSON line is malformed or outside the supported limits."""


@dataclass(frozen=True)
class RedactionFinding:
    """One redaction rule that fired ``count`` times at the JSON path ``path``."""

    path: str
    rule: str
    count: int


@dataclass(frozen=True)
class RedactedRecord:
    """A redacted copy of a log record plus the findings that produced it."""

    record: dict[str, Any]
    findings: tuple[RedactionFinding, ...]


def _replace_with_marker(match: re.Match[str]) -> str | None:
    return REDACTED


def _bearer(match: re.Match[str]) -> str | None:
    return f"{match.group(1)}{match.group(2)}{REDACTED}"


def _url_credentials(match: re.Match[str]) -> str | None:
    if match.group(3) == REDACTED:
        return None
    return f"{match.group(1)}{match.group(2)}:{REDACTED}@"


def _assignment(match: re.Match[str]) -> str | None:
    if match.group(2) == REDACTED:
        return None
    return f"{match.group(1)}{REDACTED}"


# (rule name, pattern, replacer); applied in this order to every string.
_TEXT_RULES: tuple[tuple[str, re.Pattern[str], _Replacer], ...] = (
    (
        "private-key",
        re.compile(r"-{5}BEGIN [A-Z0-9 ]*PRIVATE KEY-{5}(?:[\s\S]*?-{5}END [A-Z0-9 ]*PRIVATE KEY-{5})?"),
        _replace_with_marker,
    ),
    ("bearer-token", re.compile(r"(?i)\b(bearer)(\s+)([A-Za-z0-9._~+/=-]+)"), _bearer),
    (
        "url-credentials",
        re.compile(r"(?i)\b([a-z][a-z0-9+.-]*://)([^\s/:@]+):([^\s/@]+)@"),
        _url_credentials,
    ),
    (
        "token-shape",
        re.compile(r"\b(?:sk-[A-Za-z0-9_-]{16,}|AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{20,}|xox[abposr]-[A-Za-z0-9-]{10,})"),
        _replace_with_marker,
    ),
    (
        "secret-assignment",
        re.compile(
            r"(?i)(?<![A-Za-z0-9])((?:api[_-]?key|access[_-]?token|auth[_-]?token|client[_-]?secret"
            r"|secret|password|passwd|token)[\"']?\s*[:=]\s*[\"']?)([^\s\"',;&]+)"
        ),
        _assignment,
    ),
    (
        "email",
        re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}"),
        _replace_with_marker,
    ),
)


def _apply_rule(text: str, pattern: re.Pattern[str], replacer: _Replacer) -> tuple[str, int]:
    count = 0

    def repl(match: re.Match[str]) -> str:
        nonlocal count
        new = replacer(match)
        if new is None:
            return match.group(0)
        count += 1
        return new

    return pattern.sub(repl, text), count


def _redact_string(text: str, path: str, findings: list[RedactionFinding]) -> str:
    for rule, pattern, replacer in _TEXT_RULES:
        text, count = _apply_rule(text, pattern, replacer)
        if count:
            findings.append(RedactionFinding(path, rule, count))
    return text


def redact_text(text: str) -> str:
    """Return ``text`` with every secret pattern replaced by ``REDACTED``.

    Raises ``TypeError`` if ``text`` is not a ``str``.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be str, not {type(text).__name__}")
    findings: list[RedactionFinding] = []
    return _redact_string(text, "$", findings)


def _is_secret_key(key: str) -> bool:
    compact = re.sub(r"[^a-z0-9]", "", key.lower())
    return any(compact.endswith(suffix) for suffix in _SECRET_KEY_SUFFIXES)


def _check_scalar(value: object, path: str) -> None:
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise LogRedactError(f"non-finite float at {path}")
        return
    raise TypeError(f"unsupported value type {type(value).__name__} at {path}")


def _walk(value: object, path: str, depth: int, findings: list[RedactionFinding]) -> Any:
    if isinstance(value, (Mapping, list, tuple)):
        if depth >= MAX_DEPTH:
            raise LogRedactError(f"nesting deeper than {MAX_DEPTH} at {path}")
        if isinstance(value, Mapping):
            out: dict[str, Any] = {}
            for key, item in value.items():
                if not isinstance(key, str):
                    raise TypeError(f"record keys must be str, not {type(key).__name__} at {path}")
                child = f"{path}.{key}"
                if (
                    _is_secret_key(key)
                    and not isinstance(item, (Mapping, list, tuple))
                    and item is not None
                ):
                    _check_scalar(item, child)
                    if not (isinstance(item, str) and item == REDACTED):
                        findings.append(RedactionFinding(child, _SECRET_KEY_RULE, 1))
                        out[key] = REDACTED
                        continue
                out[key] = _walk(item, child, depth + 1, findings)
            return out
        return [_walk(item, f"{path}[{index}]", depth + 1, findings) for index, item in enumerate(value)]
    _check_scalar(value, path)
    if isinstance(value, str):
        return _redact_string(value, path, findings)
    return value


def redact_log_record(record: Mapping[str, Any]) -> RedactedRecord:
    """Return a redacted copy of ``record`` together with its sorted findings.

    The input is not modified. Keys keep their order. Findings are sorted by
    ``(path, rule)``. Raises ``TypeError`` for a non-mapping record, non-str keys,
    or unsupported value types; raises ``LogRedactError`` for non-finite floats
    or nesting deeper than ``MAX_DEPTH``.
    """
    if not isinstance(record, Mapping):
        raise TypeError(f"record must be a mapping, not {type(record).__name__}")
    findings: list[RedactionFinding] = []
    redacted = _walk(record, "$", 0, findings)
    findings.sort(key=lambda finding: (finding.path, finding.rule))
    return RedactedRecord(record=redacted, findings=tuple(findings))


def _reject_constant(name: str) -> None:
    raise LogRedactError(f"non-standard JSON constant {name}")


def redact_json_line(line: str) -> str:
    """Parse one JSON object ``line``, redact it and return the compact JSON text.

    Raises ``TypeError`` if ``line`` is not a ``str``; raises ``LogRedactError``
    if it is not valid JSON, is not a JSON object, or exceeds the supported limits.
    """
    if not isinstance(line, str):
        raise TypeError(f"line must be str, not {type(line).__name__}")
    try:
        parsed = json.loads(line, parse_constant=_reject_constant)
    except (ValueError, RecursionError) as exc:
        raise LogRedactError(f"malformed JSON line: {exc}") from exc
    if not isinstance(parsed, dict):
        raise LogRedactError(f"JSON line must hold an object, not {type(parsed).__name__}")
    result = redact_log_record(parsed)
    return json.dumps(result.record, ensure_ascii=False, separators=(",", ":"))
