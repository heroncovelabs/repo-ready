"""Check a runtime environment against the contract in its ``.env.example``.

Pure standard library and deterministic: the process environment is never read,
the caller passes the candidate mapping (for example ``dict(os.environ)``).
:func:`parse_env_example` turns template text into :class:`EnvExampleEntry`
records and :func:`check_env_contract` compares a candidate with them.

The template
------------
Blank lines and ``#`` comment lines are skipped.  Other lines must read
``KEY=VALUE``, optionally prefixed with ``export``.

- Single-quoted values are literal.  Double-quoted values understand the
  escapes ``\\n``, ``\\r``, ``\\t``, ``\\"``, ``\\\\`` and ``\\$``.  Quoted values
  must close on the same line.
- In an unquoted value, ``#`` starts a comment at the beginning of the value or
  after whitespace, so ``http://host/#top`` is kept whole.
- An inline comment may hold ``type: int``, ``type: bool``, ``type: url`` or
  ``type: secret`` (case-insensitive).  Other keys are plain strings.
- Every key is required unless its inline comment starts with ``optional``, or
  has ``optional`` right after the type: ``# type: int, optional``.

Malformed lines, unknown types and duplicate keys raise
:class:`EnvExampleError`, which names the line but never quotes its content.

Types
-----
``int`` is an optionally signed run of ASCII digits; ``bool`` is one of
``true/false/1/0/yes/no/on/off`` in any case; ``url`` needs a scheme and a host
and has no whitespace; ``secret`` is any non-empty text.  An empty value is
present, not missing, but does not satisfy any of these types.

Masking
-------
Only type mismatches display a value.  It is replaced by :data:`MASK` when the
key is annotated ``secret`` or has a sensitive name (see
:func:`is_sensitive_name`), when it contains the value of such a key, or when it
embeds ``user:password@`` credentials.  The mask has a fixed width, so it does
not reveal the length of the value.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any
from urllib.parse import urlsplit

__all__ = [
    "EXTRA_KEY",
    "KINDS",
    "MASK",
    "MISSING_KEY",
    "TYPES",
    "TYPE_MISMATCH",
    "EnvContractFinding",
    "EnvContractReport",
    "EnvExampleEntry",
    "EnvExampleError",
    "check_env_contract",
    "is_sensitive_name",
    "parse_env_example",
]

#: Types accepted in an inline ``# type:`` annotation.
TYPES: tuple[str, ...] = ("int", "bool", "url", "secret")
_STRING = "string"

#: Finding kinds, in report order.
MISSING_KEY = "missing_key"
EXTRA_KEY = "extra_key"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING_KEY, EXTRA_KEY, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Replacement for every sensitive value.
MASK = "***"

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_LINE_RE = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)")
_QUOTED_RE = re.compile(r"""(?:"((?:[^"\\]|\\.)*)"|'([^']*)')\s*(?:#(.*))?""")
_COMMENT_START_RE = re.compile(r"(?:^|\s)#")
_ESCAPE_RE = re.compile(r'\\([nrt"\\$])')
_ESCAPES = {"n": "\n", "r": "\r", "t": "\t"}
_TYPE_RE = re.compile(r"\btype\s*:\s*(int|bool|url|secret)(?![\w|-])", re.IGNORECASE)
_TYPE_PREFIX_RE = re.compile(r"type\s*:", re.IGNORECASE)
_OPTIONAL_RE = re.compile(r"[\s,;]*optional\b", re.IGNORECASE)

_INT_RE = re.compile(r"[+-]?[0-9]+")
_BOOLEANS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})

#: Sensitive anywhere in a name once separators are removed.
_SENSITIVE_PARTS = (
    "secret",
    "password",
    "passwd",
    "passphrase",
    "passcode",
    "token",
    "credential",
    "apikey",
    "accesskey",
    "privatekey",
    "connectionstring",
)
#: Sensitive as a whole word of a name.
_SENSITIVE_WORDS = frozenset(
    {
        "authorization",
        "bearer",
        "cookie",
        "cookies",
        "cred",
        "creds",
        "dsn",
        "jwt",
        "keys",
        "pin",
        "salt",
        "signature",
    }
)
#: Sensitive at the end of a word, as in ``PGPASS`` or ``OAUTH``.
_SENSITIVE_ENDINGS = ("auth", "key", "pass", "pw", "pwd")
_WORD_RE = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+")
_CREDENTIALS_RE = re.compile(r":[^@]*@")


class EnvExampleError(ValueError):
    """A ``.env.example`` line that cannot be parsed; ``line`` is 1-based."""

    def __init__(self, line: int, reason: str) -> None:
        super().__init__(f"line {line}: {reason}")
        self.line = line


@dataclass(frozen=True)
class EnvExampleEntry:
    """One documented key; ``value`` is raw and therefore left out of ``repr``."""

    name: str
    value: str = field(repr=False)
    type: str
    required: bool
    line: int

    @property
    def sensitive(self) -> bool:
        """Whether values of this key must be masked."""
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvContractFinding:
    """One contract violation; ``line`` is ``0`` for an undocumented key."""

    kind: str
    key: str
    line: int
    message: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EnvContractReport:
    """Findings sorted by kind in :data:`KINDS` order, then key."""

    findings: tuple[EnvContractFinding, ...]

    @property
    def ok(self) -> bool:
        """Return ``True`` when the candidate satisfies the contract."""
        return not self.findings

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "findings": [finding.to_dict() for finding in self.findings]}

    def render(self) -> str:
        """Return the findings as text, one per line."""
        if self.ok:
            return "environment matches .env.example"
        return "\n".join(f"{finding.kind}: {finding.message}" for finding in self.findings)


def is_sensitive_name(name: str) -> bool:
    """Whether ``name`` suggests a secret, as in ``DB_PASSWORD`` or ``apiKey``."""
    compact = re.sub(r"[^a-z]", "", name.lower())
    if any(part in compact for part in _SENSITIVE_PARTS):
        return True
    words = [word.lower() for word in _WORD_RE.findall(name)]
    return any(word in _SENSITIVE_WORDS or word.endswith(_SENSITIVE_ENDINGS) for word in words)


def _split_value(raw: str, line: int) -> tuple[str, str]:
    """Return ``(value, comment)`` for the text after ``=``."""
    if raw[:1] in ("'", '"'):
        match = _QUOTED_RE.fullmatch(raw)
        if match is None:
            raise EnvExampleError(line, "malformed quoted value")
        double, single, comment = match.groups()
        if double is None:
            value = single
        else:
            value = _ESCAPE_RE.sub(lambda escape: _ESCAPES.get(escape[1], escape[1]), double)
        return value, (comment or "").strip()
    start = _COMMENT_START_RE.search(raw)
    if start is None:
        return raw, ""
    return raw[: start.start()].rstrip(), raw[start.end() :].strip()


def _parse_comment(comment: str, line: int) -> tuple[str, bool]:
    """Return ``(type, required)`` declared by an inline comment."""
    match = _TYPE_RE.search(comment)
    if match is None:
        if _TYPE_PREFIX_RE.match(comment):
            raise EnvExampleError(line, f"unknown type annotation, expected one of {', '.join(TYPES)}")
        return _STRING, _OPTIONAL_RE.match(comment) is None
    optional = _OPTIONAL_RE.match(comment) or _OPTIONAL_RE.match(comment, match.end())
    return match[1].lower(), optional is None


def parse_env_example(text: str) -> tuple[EnvExampleEntry, ...]:
    """Parse ``.env.example`` text into entries, in file order.

    Raises:
        TypeError: When ``text`` is not a string.
        EnvExampleError: When a line is malformed, has an unknown type
            annotation or repeats a key.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}")
    entries: dict[str, EnvExampleEntry] = {}
    lines = text.removeprefix(_BOM).replace("\r\n", "\n").split("\n")
    for number, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE_RE.fullmatch(stripped)
        if match is None:
            raise EnvExampleError(number, "not a KEY=VALUE assignment")
        name = match[1]
        if name in entries:
            raise EnvExampleError(number, f"{name} is already defined on line {entries[name].line}")
        value, comment = _split_value(match[2], number)
        var_type, required = _parse_comment(comment, number)
        entries[name] = EnvExampleEntry(name, value, var_type, required, number)
    return tuple(entries.values())


def _is_url(value: str) -> bool:
    if any(char.isspace() for char in value):
        return False
    try:
        parts = urlsplit(value)
        parts.port  # Raises ValueError when the port is not a valid number.
    except ValueError:
        return False
    return bool(parts.scheme and parts.hostname)


def _matches_type(value: str, var_type: str) -> bool:
    if var_type == "int":
        return _INT_RE.fullmatch(value) is not None
    if var_type == "bool":
        return value.lower() in _BOOLEANS
    if var_type == "url":
        return _is_url(value)
    if var_type == "secret":
        return bool(value)
    return True


def _display(entry: EnvExampleEntry, value: str, secrets: set[str]) -> str:
    """Return ``value`` for a message, masked when it could reveal a secret."""
    if entry.sensitive or _CREDENTIALS_RE.search(value) or any(secret in value for secret in secrets):
        return MASK
    return repr(value)


def _validate_candidate(candidate: object) -> None:
    if not isinstance(candidate, Mapping):
        raise TypeError(f"candidate must be a mapping, got {type(candidate).__name__}")
    for key, value in candidate.items():
        if not isinstance(key, str):
            raise TypeError(f"candidate keys must be strings, got {type(key).__name__}")
        if not isinstance(value, str):
            raise TypeError(f"candidate value of {key!r} must be a string, got {type(value).__name__}")


def check_env_contract(example_text: str, candidate: Mapping[str, str]) -> EnvContractReport:
    """Validate ``candidate`` against the contract in ``example_text``.

    Reports required keys that are absent, keys the template does not document
    and values that do not match their annotated type.

    Raises:
        TypeError: When ``example_text`` is not a string, or ``candidate`` is
            not a mapping of strings to strings.
        EnvExampleError: When the template cannot be parsed.
    """
    entries = {entry.name: entry for entry in parse_env_example(example_text)}
    _validate_candidate(candidate)

    secrets = {entry.value for entry in entries.values() if entry.sensitive}
    for key, value in candidate.items():
        if entries[key].sensitive if key in entries else is_sensitive_name(key):
            secrets.add(value)
    secrets.discard("")

    findings: list[EnvContractFinding] = []
    for name, entry in entries.items():
        if name not in candidate:
            if entry.required:
                message = f"{name!r} is required but not set"
                findings.append(EnvContractFinding(MISSING_KEY, name, entry.line, message))
        elif not _matches_type(candidate[name], entry.type):
            shown = _display(entry, candidate[name], secrets)
            message = f"{name!r} must be of type {entry.type}, got {shown}"
            findings.append(EnvContractFinding(TYPE_MISMATCH, name, entry.line, message))
    for key in candidate:
        if key not in entries:
            message = f"{key!r} is set but not documented in .env.example"
            findings.append(EnvContractFinding(EXTRA_KEY, key, 0, message))
    findings.sort(key=lambda finding: (_KIND_ORDER[finding.kind], finding.key))
    return EnvContractReport(tuple(findings))
