"""Deterministic redaction of secrets in structured JSON log records (d28f-158).

Every redacted span is replaced by a ``[REDACTED:<kind>]`` marker, where kind is:

- ``sensitive_field``: the whole value of a field whose name denotes a secret
  (``password``, ``db_password``, ``api-key``, ``Authorization``, ...);
- ``bearer_token``: the token after ``Bearer``;
- ``api_key``: a well-known key shape (``sk-``, ``sk_live_``, ``AKIA``,
  ``ghp_``, ``github_pat_``, ``AIza``, ``xox?-``);
- ``credential``: the value in ``password=...`` / ``token: ...`` text, or in an
  ``Authorization: Basic ...`` / ``Authorization: Token ...`` header;
- ``url_credential``: the ``user:password`` part of a URL;
- ``email``: an email address.

Records must be JSON objects made only of ``dict`` (with ``str`` keys),
``list``, ``str``, ``int``, finite ``float``, ``bool`` and ``None``, nested at
most :data:`MAX_DEPTH` containers deep. Anything else raises
:class:`LogRedactError`, whose messages never quote record contents.

Output object keys are sorted, so equal inputs always give identical output.
The input record is never modified.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

MAX_DEPTH = 64

# Field names are compared lowercased with "-" and "_" removed.
_EXACT_FIELDS = frozenset(
    {"token", "pwd", "authorization", "proxyauthorization", "cookie", "setcookie"}
)
_FIELD_SUFFIXES = (
    "password",
    "passwd",
    "secret",
    "secretkey",
    "secretaccesskey",
    "privatekey",
    "apikey",
    "accesstoken",
    "refreshtoken",
    "authtoken",
    "bearertoken",
    "sessiontoken",
    "idtoken",
)

_MARKER_RE = re.compile(
    r"\[REDACTED:(?:sensitive_field|bearer_token|api_key|credential|url_credential|email)\]"
)
_TRAILING_RE = re.compile(r"[)\]}>.:!?]*")

# Each pattern marks the text to replace with the named group "secret".
_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "url_credential",
        re.compile(r"://(?P<secret>[^\s/?#:@\"']*:[^\s/?#\"']*)@"),
    ),
    (
        "credential",
        re.compile(
            r"\bauthorization[\"']?\s*[:=]\s*[\"']?(?:basic|token)\s+"
            r"(?P<secret>[^\s,;\"']+)",
            re.IGNORECASE,
        ),
    ),
    (
        "bearer_token",
        re.compile(
            r"\bauthorization[\"']?\s*[:=]\s*[\"']?bearer\s+"
            r"(?P<secret>[A-Za-z0-9._~+/-]+=*)",
            re.IGNORECASE,
        ),
    ),
    (
        # Outside a header, skip short strings and plain words ("bearer instrument").
        "bearer_token",
        re.compile(
            r"\b(?i:bearer)\s+(?![A-Za-z]?[a-z]*(?![A-Za-z0-9._~+/=-]))"
            r"(?![A-Za-z]+\.(?![A-Za-z0-9]))"
            r"(?P<secret>[A-Za-z0-9._~+/-]{8,}=*)"
        ),
    ),
    (
        "api_key",
        re.compile(
            r"(?<![A-Za-z0-9_-])(?P<secret>"
            r"sk-(?=[A-Za-z_-]*[0-9])[A-Za-z0-9_-]{20,}"
            r"|[sr]k_(?:live|test)_[A-Za-z0-9]{16,}"
            r"|AKIA[0-9A-Z]{16}"
            r"|gh[pousr]_[A-Za-z0-9]{36}"
            r"|github_pat_[A-Za-z0-9_]{22,}"
            r"|AIza[A-Za-z0-9_-]{35}"
            r"|xox[abprs]-[A-Za-z0-9-]{10,}"
            r")(?![A-Za-z0-9_-])"
        ),
    ),
    (
        "credential",
        re.compile(
            r"(?<![A-Za-z0-9])(?:password|passwd|pwd|secret|secret[_-]key|api[_-]?key"
            r"|(?:access|refresh|auth|id|session)[_-]?token|token)"
            r"[\"']?\s*[:=]\s*"
            r"(?:\"(?P<secret>[^\"\r\n]+)\"|'(?P<quoted>[^'\r\n]+)'"
            r"|(?P<bare>[^\s,;&\"']+))",
            re.IGNORECASE,
        ),
    ),
    (
        # The lookbehind keeps matching linear; "icon@2x.png" is not an address.
        "email",
        re.compile(
            r"(?<![\w.%+'-])(?P<secret>[\w.%+'-]+@(?![0-9]+x\.)"
            r"(?:[\w-]+\.)+[^\W\d_]{2,})(?![\w-])"
        ),
    ),
)


class LogRedactError(ValueError):
    """Raised when a log record or log line is invalid."""


@dataclass(frozen=True)
class RedactionResult:
    """A redacted record and how many redactions of each kind it received.

    ``counts`` holds ``(kind, count)`` pairs sorted by kind.
    """

    record: dict[str, object]
    counts: tuple[tuple[str, int], ...]

    @property
    def total(self) -> int:
        """Total number of redactions."""
        return sum(count for _, count in self.counts)

    def to_json(self) -> str:
        """Return the record as one compact JSON line with sorted keys."""
        return json.dumps(self.record, sort_keys=True, separators=(",", ":"), allow_nan=False)


def redact_text(text: str) -> str:
    """Return ``text`` with every recognised secret replaced by a marker."""
    if not isinstance(text, str):
        raise LogRedactError("text must be a string")
    return _redact_string(text, Counter())


def redact_record(record: dict[str, object]) -> RedactionResult:
    """Validate and redact one structured log record."""
    if not isinstance(record, dict):
        raise LogRedactError("record must be a JSON object")
    _validate(record, 1)
    counts: Counter[str] = Counter()
    redacted = _redact_object(record, counts)
    return RedactionResult(redacted, tuple(sorted(counts.items())))


def redact_json_line(line: str) -> RedactionResult:
    """Parse one JSON object from ``line`` and redact it.

    Duplicate object keys, ``NaN``/``Infinity`` and non-object documents are
    rejected.
    """
    if not isinstance(line, str):
        raise LogRedactError("line must be a string")
    try:
        record = json.loads(
            line, object_pairs_hook=_unique_object, parse_constant=_reject_constant
        )
    except LogRedactError:
        raise
    except (ValueError, RecursionError):
        raise LogRedactError("line is not valid JSON") from None
    return redact_record(record)


def redact_json_lines(lines: Iterable[str]) -> tuple[RedactionResult, ...]:
    """Redact each JSON line in order; any invalid line rejects the whole batch.

    Blank lines are invalid. The error names the 1-based line number.
    """
    if isinstance(lines, (str, bytes)) or not isinstance(lines, Iterable):
        raise LogRedactError("lines must be an iterable of strings")
    results: list[RedactionResult] = []
    for number, line in enumerate(lines, start=1):
        try:
            results.append(redact_json_line(line))
        except LogRedactError as exc:
            raise LogRedactError(f"line {number}: {exc}") from None
    return tuple(results)


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise LogRedactError("duplicate object key")
    return result


def _reject_constant(_: str) -> None:
    raise LogRedactError("non-finite number")


def _validate(value: object, depth: int) -> None:
    """Check ``value``, including parts that redaction will later discard."""
    if isinstance(value, (dict, list)):
        if depth > MAX_DEPTH:
            raise LogRedactError("record is nested too deeply")
        if isinstance(value, dict):
            if not all(isinstance(key, str) for key in value):
                raise LogRedactError("object keys must be strings")
            children: Iterable[object] = value.values()
        else:
            children = value
        for child in children:
            _validate(child, depth + 1)
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise LogRedactError("non-finite number")
    elif value is not None and not isinstance(value, (str, int)):
        raise LogRedactError("unsupported value type")


def _is_sensitive_field(name: str) -> bool:
    normalized = name.lower().replace("-", "").replace("_", "")
    return normalized in _EXACT_FIELDS or normalized.endswith(_FIELD_SUFFIXES)


def _redact_object(obj: dict[str, object], counts: Counter[str]) -> dict[str, object]:
    """Redact keys and values; keys that become equal get a ``#2``, ``#3`` suffix."""
    cleaned: dict[str, object] = {}
    # Unchanged keys are reserved first so a redacted key can never replace one.
    taken = {key for key in obj if _redact_string(key, Counter()) == key}
    for key in sorted(obj):
        new_key = _redact_string(key, counts)
        if new_key != key:
            base, suffix = new_key, 2
            while new_key in taken:
                new_key = f"{base}#{suffix}"
                suffix += 1
            taken.add(new_key)
        value = obj[key]
        if _is_sensitive_field(key) and not _is_blank(value):
            counts["sensitive_field"] += 1
            cleaned[new_key] = "[REDACTED:sensitive_field]"
        else:
            cleaned[new_key] = _redact_value(value, counts)
    return dict(sorted(cleaned.items()))


def _is_blank(value: object) -> bool:
    """True for values that hold no secret: null, booleans, empties and markers."""
    if value is None or isinstance(value, bool):
        return True
    if isinstance(value, str):
        return not value or _MARKER_RE.fullmatch(value) is not None
    return isinstance(value, (dict, list)) and not value


def _redact_value(value: object, counts: Counter[str]) -> object:
    if isinstance(value, dict):
        return _redact_object(value, counts)
    if isinstance(value, list):
        return [_redact_value(item, counts) for item in value]
    if isinstance(value, str):
        return _redact_string(value, counts)
    return value


def _redact_string(text: str, counts: Counter[str]) -> str:
    for kind, pattern in _RULES:

        def replace(match: re.Match[str], kind: str = kind) -> str:
            groups = match.groupdict()
            name = next(n for n in ("secret", "quoted", "bare") if groups.get(n) is not None)
            secret = match.group(name)
            marker = _MARKER_RE.match(secret)
            if marker and _TRAILING_RE.fullmatch(secret, marker.end()):
                return match.group()
            counts[kind] += 1
            start, end = (i - match.start() for i in match.span(name))
            whole = match.group()
            return f"{whole[:start]}[REDACTED:{kind}]{whole[end:]}"

        text = pattern.sub(replace, text)
    return text
