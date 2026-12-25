"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` reads the
text of a ``.env.example`` file into :class:`EnvKeySpec` entries and
:func:`check_env_contract` validates a candidate mapping (for example
``os.environ``) against them, returning a sorted list of :class:`EnvIssue`.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Each entry is ``KEY=value`` with an optional ``export`` prefix.  Keys match
  ``[A-Za-z_][A-Za-z0-9_]*``.
- Values may be unquoted (trailing whitespace stripped, a `` #`` starts an
  inline comment), single-quoted (literal) or double-quoted (``\\"``,
  ``\\\\``, ``\\n`` and ``\\t`` escapes).
- An inline comment may carry ``type: int``, ``type: bool``, ``type: url`` or
  ``type: secret``, and the word ``optional`` to mark the key as not
  required.  Untyped keys accept any string.

Malformed lines, duplicate keys and unknown types raise :class:`ValueError`
naming the line number; the line's value is never included.

Masking
-------
A value whose key is annotated ``type: secret`` or whose name contains a
sensitive token (see :data:`SENSITIVE_TOKENS`, e.g. ``DB_PASSWORD``,
``API_KEY``) is shown as :data:`MASK` in every message.  Messages for other
keys may quote the offending value; example defaults are never quoted.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

__all__ = [
    "EXTRA_KEY",
    "KINDS",
    "MASK",
    "MISSING_KEY",
    "SENSITIVE_TOKENS",
    "TYPES",
    "TYPE_MISMATCH",
    "EnvIssue",
    "EnvKeySpec",
    "check_env_contract",
    "format_issues",
    "is_sensitive",
    "parse_env_example",
]

#: Issue kinds, in report order.
MISSING_KEY = "missing_key"
EXTRA_KEY = "extra_key"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING_KEY, EXTRA_KEY, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Supported ``# type:`` annotations.
TYPES: tuple[str, ...] = ("int", "bool", "url", "secret")

#: Replacement for every sensitive value in diagnostics.
MASK = "***"

#: Underscore-separated name tokens that make a key sensitive.
SENSITIVE_TOKENS = frozenset(
    {"SECRET", "PASSWORD", "PASSWD", "PWD", "TOKEN", "KEY", "APIKEY", "CREDENTIAL", "CREDENTIALS", "AUTH", "PRIVATE"}
)

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_RE = re.compile(r"\btype:\s*([A-Za-z]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b")
_INT_RE = re.compile(r"[+-]?\d+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n", "t": "\t"}


@dataclass(frozen=True)
class EnvKeySpec:
    """One documented key from ``.env.example``.

    ``type`` is one of :data:`TYPES` or ``None`` for an untyped key; ``line``
    is the 1-based line it was declared on.
    """

    name: str
    default: str
    type: str | None
    required: bool
    line: int

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive(self.name)


@dataclass(frozen=True)
class EnvIssue:
    """One result of :func:`check_env_contract`; ``message`` is already masked."""

    kind: str
    key: str
    message: str


def is_sensitive(name: str) -> bool:
    """Whether ``name`` contains a token from :data:`SENSITIVE_TOKENS`."""
    return any(token in SENSITIVE_TOKENS for token in name.upper().split("_"))


def _parse_double_quoted(body: str, lineno: int) -> tuple[str, str]:
    """Return ``(value, rest)`` for ``body`` following an opening ``"``."""
    chars: list[str] = []
    index = 0
    while index < len(body):
        char = body[index]
        if char == "\\" and index + 1 < len(body) and body[index + 1] in _ESCAPES:
            chars.append(_ESCAPES[body[index + 1]])
            index += 2
            continue
        if char == '"':
            return "".join(chars), body[index + 1 :]
        chars.append(char)
        index += 1
    raise ValueError(f"line {lineno}: unterminated double-quoted value")


def _parse_value(raw: str, lineno: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, inline_comment)``."""
    raw = raw.lstrip()
    if raw[:1] in ("'", '"'):
        if raw[0] == '"':
            value, rest = _parse_double_quoted(raw[1:], lineno)
        else:
            close = raw.find("'", 1)
            if close < 0:
                raise ValueError(f"line {lineno}: unterminated single-quoted value")
            value, rest = raw[1:close], raw[close + 1 :]
        rest = rest.strip()
        if rest and not rest.startswith("#"):
            raise ValueError(f"line {lineno}: unexpected text after quoted value")
        return value, rest[1:]
    if raw.startswith("#"):
        return "", raw[1:]
    match = re.search(r"\s#", raw)
    if match is None:
        return raw.rstrip(), ""
    return raw[: match.start()].rstrip(), raw[match.end() :]


def parse_env_example(text: str) -> list[EnvKeySpec]:
    """Parse ``.env.example`` text into key specs, in file order.

    Raises:
        ValueError: On a malformed line, duplicate key or unknown type.
    """
    specs: list[EnvKeySpec] = []
    seen: set[str] = set()
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[len("export ") :].lstrip()
        name, sep, raw_value = stripped.partition("=")
        name = name.strip()
        if not sep or not _KEY_RE.fullmatch(name):
            raise ValueError(f"line {lineno}: expected KEY=value")
        if name in seen:
            raise ValueError(f"line {lineno}: duplicate key {name!r}")
        seen.add(name)
        default, comment = _parse_value(raw_value, lineno)
        type_match = _TYPE_RE.search(comment)
        value_type = type_match.group(1).lower() if type_match else None
        if value_type is not None and value_type not in TYPES:
            raise ValueError(f"line {lineno}: unknown type {type_match.group(1)!r} for key {name!r}")
        required = _OPTIONAL_RE.search(comment) is None
        specs.append(EnvKeySpec(name, default, value_type, required, lineno))
    return specs


def _type_error(value_type: str | None, value: str) -> str | None:
    """Return why ``value`` does not match ``value_type``, or ``None`` if it does."""
    if value_type == "int" and not _INT_RE.fullmatch(value.strip()):
        return "expected int"
    if value_type == "bool" and value.strip().lower() not in _BOOL_VALUES:
        return "expected bool (true/false/1/0/yes/no/on/off)"
    if value_type == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return "expected url"
        if not parts.scheme or not parts.netloc:
            return "expected url with scheme and host"
    if value_type == "secret" and not value:
        return "expected non-empty secret"
    return None


def check_env_contract(
    example: str | Iterable[EnvKeySpec],
    env: Mapping[str, str],
    allow_extra: Iterable[str] = (),
) -> list[EnvIssue]:
    """Validate ``env`` against the ``.env.example`` contract ``example``.

    Args:
        example: ``.env.example`` text or specs from :func:`parse_env_example`.
        env: The candidate runtime mapping of key to string value.
        allow_extra: Undocumented keys to accept silently (e.g. ``PATH``).

    Returns:
        Issues sorted by kind (:data:`KINDS` order) then key.  Sensitive
        values are replaced with :data:`MASK`.

    Raises:
        TypeError: When a key or value of ``env`` is not a string.
        ValueError: When ``example`` text cannot be parsed.
    """
    specs = parse_env_example(example) if isinstance(example, str) else list(example)
    documented = {spec.name: spec for spec in specs}
    for key, value in env.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError(f"env keys and values must be strings (key {key!r})")
    allowed = set(allow_extra)
    issues: list[EnvIssue] = []
    for spec in specs:
        if spec.name not in env:
            if spec.required:
                issues.append(EnvIssue(MISSING_KEY, spec.name, f"{spec.name}: required key is missing"))
            continue
        reason = _type_error(spec.type, env[spec.name])
        if reason is not None:
            shown = MASK if spec.sensitive else repr(env[spec.name])
            issues.append(EnvIssue(TYPE_MISMATCH, spec.name, f"{spec.name}: {reason}, got {shown}"))
    for key in env:
        if key not in documented and key not in allowed:
            issues.append(EnvIssue(EXTRA_KEY, key, f"{key}: key is not documented in .env.example"))
    return sorted(issues, key=lambda issue: (_KIND_ORDER[issue.kind], issue.key))


def format_issues(issues: Iterable[EnvIssue]) -> str:
    """Render issues one per line as ``kind: message``; ``""`` when there are none."""
    return "\n".join(f"{issue.kind}: {issue.message}" for issue in issues)
