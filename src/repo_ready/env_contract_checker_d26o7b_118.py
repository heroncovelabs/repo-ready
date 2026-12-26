"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic: nothing is read from ``os.environ``
implicitly; callers pass the candidate mapping (for example
``dict(os.environ)``).

The ``.env.example`` format
---------------------------
One ``KEY=value`` assignment per line, optionally prefixed with ``export``.
Blank lines and lines starting with ``#`` are ignored.  Values may be single-
or double-quoted (double quotes understand ``\\"`` and ``\\\\`` escapes); an
unquoted value ends at the first ``#`` that starts the value or follows
whitespace.  The inline comment after a value may carry annotations:

- ``type: int|bool|url|secret`` sets the expected type (default ``str``);
- the word ``optional`` makes the key optional (keys are required otherwise).

For example ``PORT=8080  # type: int`` or ``SENTRY_DSN=  # type: url, optional``.
Malformed lines, duplicate keys and unknown types raise :class:`ValueError`
naming the line number, never the value.

Findings
--------
:func:`check_env_contract` returns :class:`EnvFinding` objects sorted by kind
(:data:`KINDS` order) then key:

- ``missing_key``: a required key absent from the candidate;
- ``extra_key``: a candidate key the example does not document;
- ``type_mismatch``: a documented key whose value does not parse as its type.

Values shown in findings are masked as :data:`MASK` when the key is annotated
``secret`` or its name looks sensitive (``PASSWORD``, ``TOKEN``, ``API_KEY``
and similar), so raw secrets never reach diagnostic output.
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
    "TYPE_MISMATCH",
    "TYPES",
    "EnvEntry",
    "EnvFinding",
    "check_env_contract",
    "format_findings",
    "is_sensitive_name",
    "parse_env_example",
]

#: Finding kinds, in report order.
MISSING_KEY = "missing_key"
EXTRA_KEY = "extra_key"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING_KEY, EXTRA_KEY, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Supported value types; ``str`` is the default when no annotation is given.
TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")

#: Replacement shown for every masked value (fixed width, so length never leaks).
MASK = "****"

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z_]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?\d+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_RE = re.compile(
    r"(?:^|_)(?:SECRET|TOKEN|PASSWORD|PASSWD|PWD|PASS|API_?KEY|PRIVATE_?KEY|ACCESS_?KEY"
    r"|CREDENTIALS?|AUTH|SESSION|COOKIE|SALT|SIGNING_?KEY)(?:_|$)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class EnvEntry:
    """One documented key from a ``.env.example`` file."""

    key: str
    example: str
    type: str = "str"
    required: bool = True
    line: int = 0

    @property
    def sensitive(self) -> bool:
        """Whether values of this key must be masked in diagnostics."""
        return self.type == "secret" or is_sensitive_name(self.key)


@dataclass(frozen=True)
class EnvFinding:
    """One contract violation; ``value`` is already masked when sensitive."""

    kind: str
    key: str
    message: str
    value: str | None = None


def is_sensitive_name(key: str) -> bool:
    """Whether ``key`` looks like it names a secret (``DB_PASSWORD``, ``API_KEY``...)."""
    return bool(_SENSITIVE_RE.search(key))


def _split_value(raw: str, line_no: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, comment)``."""
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        quote = raw[0]
        chars: list[str] = []
        index = 1
        while index < len(raw):
            char = raw[index]
            if quote == '"' and char == "\\" and index + 1 < len(raw):
                chars.append(raw[index + 1])
                index += 2
                continue
            if char == quote:
                break
            chars.append(char)
            index += 1
        else:
            raise ValueError(f"line {line_no}: unterminated quoted value")
        rest = raw[index + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise ValueError(f"line {line_no}: unexpected text after quoted value")
        return "".join(chars), rest[1:]
    if raw.startswith("#"):
        return "", raw[1:]
    match = re.search(r"\s#", raw)
    if match is None:
        return raw, ""
    return raw[: match.start()].rstrip(), raw[match.end() :]


def parse_env_example(text: str) -> tuple[EnvEntry, ...]:
    """Parse ``.env.example`` text into entries, in file order.

    Raises:
        ValueError: On a malformed line, a duplicate key or an unknown type.
    """
    entries: list[EnvEntry] = []
    seen: set[str] = set()
    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[len("export ") :].lstrip()
        key, sep, raw_value = stripped.partition("=")
        key = key.strip()
        if not sep or not _KEY_RE.fullmatch(key):
            raise ValueError(f"line {line_no}: expected KEY=value")
        if key in seen:
            raise ValueError(f"line {line_no}: duplicate key {key!r}")
        seen.add(key)
        value, comment = _split_value(raw_value, line_no)
        type_match = _TYPE_RE.search(comment)
        value_type = type_match.group(1).lower() if type_match else "str"
        if value_type not in TYPES:
            raise ValueError(f"line {line_no}: unknown type {value_type!r} for {key!r}")
        entries.append(
            EnvEntry(
                key=key,
                example=value,
                type=value_type,
                required=not _OPTIONAL_RE.search(comment),
                line=line_no,
            )
        )
    return tuple(entries)


def _matches_type(value: str, value_type: str) -> bool:
    if value_type == "int":
        return bool(_INT_RE.fullmatch(value.strip()))
    if value_type == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if value_type == "url":
        parts = urlsplit(value.strip())
        return bool(parts.scheme and parts.netloc)
    if value_type == "secret":
        return bool(value)
    return True


def _display(value: str, sensitive: bool) -> str:
    return MASK if sensitive else repr(value)


def check_env_contract(
    example: str | Iterable[EnvEntry], candidate: Mapping[str, str]
) -> list[EnvFinding]:
    """Validate ``candidate`` against a ``.env.example`` contract.

    Args:
        example: ``.env.example`` text or entries from :func:`parse_env_example`.
        candidate: The runtime mapping to check, e.g. ``dict(os.environ)``.

    Returns:
        Findings sorted by kind (:data:`KINDS` order) then key; empty when the
        candidate satisfies the contract.
    """
    entries = parse_env_example(example) if isinstance(example, str) else tuple(example)
    documented = {entry.key: entry for entry in entries}
    findings: list[EnvFinding] = []
    for entry in entries:
        if entry.key not in candidate:
            if entry.required:
                findings.append(
                    EnvFinding(MISSING_KEY, entry.key, f"{entry.key}: required key is missing")
                )
            continue
        value = candidate[entry.key]
        if not _matches_type(value, entry.type):
            shown = _display(value, entry.sensitive)
            findings.append(
                EnvFinding(
                    TYPE_MISMATCH,
                    entry.key,
                    f"{entry.key}: expected {entry.type}, got {shown}",
                    shown,
                )
            )
    for key in candidate:
        if key not in documented:
            shown = _display(candidate[key], is_sensitive_name(key))
            findings.append(
                EnvFinding(EXTRA_KEY, key, f"{key}: undocumented key (value {shown})", shown)
            )
    return sorted(findings, key=lambda finding: (_KIND_ORDER[finding.kind], finding.key))


def format_findings(findings: Iterable[EnvFinding]) -> str:
    """Render findings as one ``kind: message`` line each (values already masked)."""
    return "\n".join(f"{finding.kind}: {finding.message}" for finding in findings)
