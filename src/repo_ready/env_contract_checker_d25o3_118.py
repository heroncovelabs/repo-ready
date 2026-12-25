"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` reads the
contract and :func:`check_env_contract` validates a candidate mapping (for
example ``os.environ``) against it.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Entries are ``KEY=value`` with an optional leading ``export``.
- Values may be unquoted, ``'single quoted'`` (taken literally) or
  ``"double quoted"`` (``\\"``, ``\\\\``, ``\\n`` and ``\\t`` escapes).  A
  ``#`` inside quotes is part of the value; after an unquoted value it starts a
  comment only when preceded by whitespace.
- The inline comment may carry ``type: int|bool|url|secret`` and the word
  ``optional``, e.g. ``PORT=8000  # type: int, optional``.  Untyped entries
  accept any string.  Entries are required unless marked ``optional``.

Malformed lines, unknown types and duplicate keys raise :class:`ValueError`
naming the line number, never the line content.

Diagnostics
-----------
:func:`check_env_contract` reports ``missing`` required keys, ``extra`` keys
the contract does not document and ``type_mismatch`` values, sorted by kind and
then key.  Any value whose entry is typed ``secret`` or whose key looks
sensitive (see :func:`is_sensitive_name`) is replaced by :data:`MASK` in every
message, so raw secrets never reach logs.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

__all__ = [
    "EXTRA",
    "KINDS",
    "MASK",
    "MISSING",
    "TYPES",
    "TYPE_MISMATCH",
    "ContractReport",
    "Diagnostic",
    "EnvEntry",
    "check_env_contract",
    "is_sensitive_name",
    "parse_env_example",
]

MISSING = "missing"
EXTRA = "extra"
TYPE_MISMATCH = "type_mismatch"
#: Diagnostic kinds, in report order.
KINDS: tuple[str, ...] = (MISSING, EXTRA, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")
#: Fixed-width replacement so masked output leaks neither content nor length.
MASK = "********"

_ENTRY = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z_]+)")
_OPTIONAL = re.compile(r"\boptional\b", re.IGNORECASE)
_SENSITIVE = re.compile(
    r"(?:^|_)(?:SECRET|PASSWORD|PASSWD|PWD|TOKEN|KEY|APIKEY|CREDENTIALS?|AUTH|PRIVATE|SALT)(?:_|$)",
    re.IGNORECASE,
)
_INT = re.compile(r"^[+-]?\d+$")
_BOOLS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n", "t": "\t"}


@dataclass(frozen=True)
class EnvEntry:
    """One documented key of a ``.env.example`` file."""

    key: str
    default: str
    type: str = "str"
    required: bool = True
    line: int = 0

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.key)


@dataclass(frozen=True)
class Diagnostic:
    """One contract violation; ``message`` never holds an unmasked secret."""

    kind: str
    key: str
    message: str


@dataclass(frozen=True)
class ContractReport:
    diagnostics: tuple[Diagnostic, ...]

    @property
    def ok(self) -> bool:
        return not self.diagnostics

    def format(self) -> str:
        if self.ok:
            return "env contract satisfied"
        return "\n".join(f"{d.kind}: {d.message}" for d in self.diagnostics)


def is_sensitive_name(key: str) -> bool:
    """Whether ``key`` names a credential-like value (``DB_PASSWORD``, ``API_TOKEN``...)."""
    return bool(_SENSITIVE.search(key))


def _split_value(raw: str, line_no: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, comment)``."""
    if raw[:1] == "'":
        end = raw.find("'", 1)
        if end < 0:
            raise ValueError(f"line {line_no}: unterminated single-quoted value")
        value, rest = raw[1:end], raw[end + 1 :]
    elif raw[:1] == '"':
        chars: list[str] = []
        index = 1
        while True:
            if index >= len(raw):
                raise ValueError(f"line {line_no}: unterminated double-quoted value")
            char = raw[index]
            if char == "\\" and index + 1 < len(raw) and raw[index + 1] in _ESCAPES:
                chars.append(_ESCAPES[raw[index + 1]])
                index += 2
                continue
            if char == '"':
                break
            chars.append(char)
            index += 1
        value, rest = "".join(chars), raw[index + 1 :]
    else:
        match = re.search(r"(?:^|\s)#", raw)
        if match is None:
            return raw.strip(), ""
        return raw[: match.start()].strip(), raw[match.end() :]
    rest = rest.strip()
    if rest and not rest.startswith("#"):
        raise ValueError(f"line {line_no}: unexpected text after quoted value")
    return value, rest[1:]


def parse_env_example(text: str) -> tuple[EnvEntry, ...]:
    """Parse ``.env.example`` text into entries, in file order."""
    entries: list[EnvEntry] = []
    seen: set[str] = set()
    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _ENTRY.match(stripped)
        if match is None:
            raise ValueError(f"line {line_no}: expected KEY=value")
        key = match.group(1)
        if key in seen:
            raise ValueError(f"line {line_no}: duplicate key {key!r}")
        seen.add(key)
        value, comment = _split_value(match.group(2), line_no)
        type_match = _TYPE_ANNOTATION.search(comment)
        type_name = type_match.group(1).lower() if type_match else "str"
        if type_name not in TYPES:
            raise ValueError(f"line {line_no}: unknown type {type_name!r} for {key!r}")
        entries.append(
            EnvEntry(
                key=key,
                default=value,
                type=type_name,
                required=_OPTIONAL.search(comment) is None,
                line=line_no,
            )
        )
    return tuple(entries)


def _matches_type(value: str, type_name: str) -> bool:
    if type_name == "int":
        return bool(_INT.match(value.strip()))
    if type_name == "bool":
        return value.strip().lower() in _BOOLS
    if type_name == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return False
        return bool(parts.scheme and parts.netloc)
    if type_name == "secret":
        return bool(value)
    return True


def _shown(value: str, sensitive: bool) -> str:
    return MASK if sensitive else repr(value)


def check_env_contract(
    example: str | tuple[EnvEntry, ...], env: Mapping[str, str]
) -> ContractReport:
    """Validate ``env`` against ``example`` (``.env.example`` text or parsed entries)."""
    entries = parse_env_example(example) if isinstance(example, str) else example
    documented = {entry.key: entry for entry in entries}
    diagnostics: list[Diagnostic] = []
    for entry in entries:
        if entry.key not in env:
            if entry.required:
                diagnostics.append(
                    Diagnostic(MISSING, entry.key, f"required key {entry.key} is not set")
                )
            continue
        value = env[entry.key]
        if not _matches_type(value, entry.type):
            diagnostics.append(
                Diagnostic(
                    TYPE_MISMATCH,
                    entry.key,
                    f"{entry.key} expected {entry.type}, got {_shown(value, entry.sensitive)}",
                )
            )
    for key in env:
        if key not in documented:
            shown = _shown(env[key], is_sensitive_name(key))
            diagnostics.append(
                Diagnostic(EXTRA, key, f"undocumented key {key} is set (value {shown})")
            )
    diagnostics.sort(key=lambda d: (_KIND_ORDER[d.kind], d.key))
    return ContractReport(tuple(diagnostics))
