"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic: nothing is read from disk or from
``os.environ`` unless the caller passes it in.

The ``.env.example`` format
---------------------------
One ``KEY=VALUE`` per line, optionally prefixed with ``export``.  Blank lines
and lines starting with ``#`` are ignored.  Values may be bare, or wrapped in
single or double quotes (a ``#`` inside quotes is part of the value; double
quotes honour backslash escapes of ``"`` and ``\\``).  A ``#`` preceded by
whitespace after a bare value, or anywhere after a closing quote, starts an
inline comment, which may carry annotations::

    PORT=8000              # type: int
    DEBUG=false            # type: bool, optional
    API_TOKEN=             # type: secret
    APP_NAME="Repo Ready"  # free text, no annotation

``type:`` is one of :data:`TYPES` (``str`` when absent).  The word
``optional`` marks a key that may be missing; every other key is required.
Malformed lines raise :class:`ValueError` naming only the line number, never
the line content.

Diagnostics
-----------
:func:`check_env_contract` returns :class:`Diagnostic` objects sorted by key,
then by kind in :data:`KINDS` order:

- ``missing_key``: a required key is absent from the candidate mapping;
- ``extra_key``: the candidate holds a key the contract does not document;
- ``type_mismatch``: a documented key holds a value that is not a valid
  ``int``, ``bool``, ``url`` or non-empty ``secret``.

A value is *sensitive* when its key is annotated ``secret`` or its name
contains a sensitive word (see :func:`is_sensitive_name`).  Sensitive values
are replaced by :data:`MASK` in every diagnostic, and any sensitive candidate
value that would otherwise appear inside another message is masked too.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

__all__ = [
    "EXTRA_KEY",
    "KINDS",
    "MASK",
    "MISSING_KEY",
    "TYPES",
    "TYPE_MISMATCH",
    "Diagnostic",
    "EnvEntry",
    "check_env_contract",
    "format_diagnostics",
    "is_sensitive_name",
    "parse_env_example",
]

MISSING_KEY = "missing_key"
EXTRA_KEY = "extra_key"
TYPE_MISMATCH = "type_mismatch"
#: Diagnostic kinds, in report order for a single key.
KINDS: tuple[str, ...] = (MISSING_KEY, EXTRA_KEY, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")
#: Fixed-width placeholder, so the mask leaks neither content nor length.
MASK = "****"

_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z_]+)")
_OPTIONAL_ANNOTATION = re.compile(r"\boptional\b", re.IGNORECASE)
_INT = re.compile(r"[+-]?\d+")
_BOOLS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_WORDS = (
    "SECRET",
    "PASSWORD",
    "PASSWD",
    "PWD",
    "TOKEN",
    "APIKEY",
    "API_KEY",
    "PRIVATE_KEY",
    "ACCESS_KEY",
    "CREDENTIAL",
    "AUTH",
)


@dataclass(frozen=True)
class EnvEntry:
    """One documented key from a ``.env.example`` file."""

    name: str
    default: str
    type: str = "str"
    required: bool = True
    line: int = 0

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class Diagnostic:
    """One contract violation; ``message`` never contains a sensitive value."""

    kind: str
    key: str
    message: str

    def __str__(self) -> str:
        return f"{self.kind}: {self.message}"


def is_sensitive_name(name: str) -> bool:
    """Whether ``name`` looks like it holds a credential (case-insensitive)."""
    upper = name.upper()
    return any(word in upper for word in _SENSITIVE_WORDS)


def _split_quoted(body: str, line_no: int) -> tuple[str, str]:
    """Split ``body`` starting with a quote into ``(value, rest_after_quote)``."""
    quote = body[0]
    chars: list[str] = []
    index = 1
    while index < len(body):
        char = body[index]
        if quote == '"' and char == "\\" and index + 1 < len(body) and body[index + 1] in '"\\':
            chars.append(body[index + 1])
            index += 2
            continue
        if char == quote:
            return "".join(chars), body[index + 1 :]
        chars.append(char)
        index += 1
    raise ValueError(f"line {line_no}: unterminated quoted value")


def _parse_line(line: str, line_no: int) -> EnvEntry | None:
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return None
    if stripped.startswith("export "):
        stripped = stripped[len("export ") :].lstrip()
    name, sep, body = stripped.partition("=")
    name = name.strip()
    if not sep:
        raise ValueError(f"line {line_no}: expected KEY=VALUE")
    if not _NAME.fullmatch(name):
        raise ValueError(f"line {line_no}: invalid key name")
    body = body.strip()
    comment = ""
    if body[:1] in ("'", '"'):
        value, rest = _split_quoted(body, line_no)
        rest = rest.strip()
        if rest and not rest.startswith("#"):
            raise ValueError(f"line {line_no}: unexpected text after quoted value")
        comment = rest[1:]
    else:
        match = re.search(r"(?:^|\s)#", body)
        if match:
            value, comment = body[: match.start()].rstrip(), body[match.end() :]
        else:
            value = body
    type_match = _TYPE_ANNOTATION.search(comment)
    value_type = type_match.group(1).lower() if type_match else "str"
    if value_type not in TYPES:
        raise ValueError(f"line {line_no}: unknown type {value_type!r}")
    return EnvEntry(
        name=name,
        default=value,
        type=value_type,
        required=not _OPTIONAL_ANNOTATION.search(comment),
        line=line_no,
    )


def parse_env_example(text: str) -> dict[str, EnvEntry]:
    """Parse ``.env.example`` text into entries keyed by name, in file order.

    Raises:
        ValueError: On a malformed line, an unknown type or a duplicate key.
    """
    entries: dict[str, EnvEntry] = {}
    for line_no, line in enumerate(text.splitlines(), start=1):
        entry = _parse_line(line, line_no)
        if entry is None:
            continue
        if entry.name in entries:
            raise ValueError(f"line {line_no}: duplicate key {entry.name!r}")
        entries[entry.name] = entry
    return entries


def _is_valid(value_type: str, value: str) -> bool:
    if value_type == "int":
        return bool(_INT.fullmatch(value.strip()))
    if value_type == "bool":
        return value.strip().lower() in _BOOLS
    if value_type == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return False
        return bool(parts.scheme) and parts.scheme.isalpha() and bool(parts.netloc)
    if value_type == "secret":
        return bool(value)
    return True


def _scrub(message: str, secrets: list[str]) -> str:
    for secret in secrets:
        message = message.replace(secret, MASK)
    return message


def check_env_contract(
    contract: str | Mapping[str, EnvEntry], env: Mapping[str, str]
) -> list[Diagnostic]:
    """Validate ``env`` against ``contract`` (``.env.example`` text or parsed entries).

    Returns diagnostics sorted by key, then kind; an empty list means ``env``
    satisfies the contract.
    """
    entries = parse_env_example(contract) if isinstance(contract, str) else contract
    diagnostics: list[Diagnostic] = []
    for name, entry in entries.items():
        if name not in env:
            if entry.required:
                diagnostics.append(
                    Diagnostic(MISSING_KEY, name, f"required key {name} is not set")
                )
            continue
        value = str(env[name])
        if not _is_valid(entry.type, value):
            shown = MASK if entry.sensitive else repr(value)
            diagnostics.append(
                Diagnostic(TYPE_MISMATCH, name, f"key {name} expects {entry.type}, got {shown}")
            )
    for name in env:
        if name not in entries:
            diagnostics.append(
                Diagnostic(EXTRA_KEY, name, f"key {name} is not documented in .env.example")
            )

    # Longest first, so a secret containing another secret is masked whole.
    secrets = sorted(
        {
            str(env[name])
            for name in env
            if str(env[name])
            and (is_sensitive_name(name) or (name in entries and entries[name].sensitive))
        },
        key=lambda secret: (-len(secret), secret),
    )
    scrubbed = [
        Diagnostic(item.kind, item.key, _scrub(item.message, secrets)) for item in diagnostics
    ]
    return sorted(scrubbed, key=lambda item: (item.key, _KIND_ORDER[item.kind]))


def format_diagnostics(diagnostics: list[Diagnostic]) -> str:
    """Render diagnostics one per line, or ``"ok"`` when there are none."""
    if not diagnostics:
        return "ok"
    return "\n".join(str(item) for item in diagnostics)
