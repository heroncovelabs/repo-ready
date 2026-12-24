"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic: :func:`parse_env_example` turns the
text of a ``.env.example`` file into an ordered mapping of :class:`EnvEntry`,
and :func:`check_env_contract` compares a candidate mapping (for example
``os.environ``) with it, returning sorted :class:`EnvDiagnostic` objects.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Entries are ``KEY=value`` with an optional ``export`` prefix.  Keys must match
  ``[A-Za-z_][A-Za-z0-9_]*``.
- Values may be unquoted, ``'single quoted'`` (taken literally) or
  ``"double quoted"`` (``\\"``, ``\\\\`` and ``\\n`` escapes).  A ``#`` inside
  quotes is part of the value; after an unquoted value a ``#`` preceded by
  whitespace starts an inline comment.
- The inline comment may carry annotations: ``# type: int``, ``bool``,
  ``url`` or ``secret`` sets the expected type, and the word ``optional``
  marks the key as not required.  Every other documented key is required.

Malformed lines, unknown types and duplicate keys raise :class:`ValueError`
naming only the line number, so example values never leak into errors.

Diagnostics
-----------
Each diagnostic has a ``kind`` (one of :data:`KINDS`), the ``key`` and a
``message``.  Values only appear in type-mismatch messages, and a value whose
key is annotated ``secret`` or has a sensitive name (see
:data:`SENSITIVE_NAME`) is always replaced by :data:`MASK`.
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
    "SENSITIVE_NAME",
    "TYPES",
    "TYPE_MISMATCH",
    "EnvDiagnostic",
    "EnvEntry",
    "check_env_contract",
    "format_diagnostics",
    "is_sensitive",
    "parse_env_example",
]

#: Diagnostic kinds, in report order.
MISSING = "missing"
EXTRA = "extra"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING, EXTRA, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Supported ``# type:`` annotations.
TYPES: tuple[str, ...] = ("int", "bool", "url", "secret")

#: Replacement shown for every sensitive value; fixed so length never leaks.
MASK = "********"

#: Key names whose values are treated as secrets even without annotation.
SENSITIVE_NAME = re.compile(
    r"SECRET|PASSWORD|PASSWD|TOKEN|API_?KEY|PRIVATE_?KEY|CREDENTIAL|AUTH|DSN|SALT",
    re.IGNORECASE,
)

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_ENTRY = re.compile(r"^(?:export\s+)?([^=\s]+)\s*=\s*(.*)$")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z_]+)")
_OPTIONAL = re.compile(r"\boptional\b", re.IGNORECASE)
_INT = re.compile(r"[+-]?[0-9]+")
_BOOLS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_DOUBLE_QUOTE_ESCAPES = {'"': '"', "\\": "\\", "n": "\n"}


@dataclass(frozen=True)
class EnvEntry:
    """One documented key from a ``.env.example`` file."""

    key: str
    default: str
    type: str | None
    required: bool
    line: int

    @property
    def secret(self) -> bool:
        """Whether values of this key must be masked in diagnostics."""
        return self.type == "secret" or is_sensitive(self.key)


@dataclass(frozen=True)
class EnvDiagnostic:
    """One problem found by :func:`check_env_contract`; never holds a raw secret."""

    kind: str
    key: str
    message: str


def is_sensitive(key: str) -> bool:
    """Whether ``key`` looks like it names a credential."""
    return SENSITIVE_NAME.search(key) is not None


def _split_double_quoted(rest: str, line_no: int) -> tuple[str, str]:
    chars: list[str] = []
    index = 1
    while index < len(rest):
        char = rest[index]
        if char == "\\" and index + 1 < len(rest) and rest[index + 1] in _DOUBLE_QUOTE_ESCAPES:
            chars.append(_DOUBLE_QUOTE_ESCAPES[rest[index + 1]])
            index += 2
            continue
        if char == '"':
            return "".join(chars), rest[index + 1 :]
        chars.append(char)
        index += 1
    raise ValueError(f"line {line_no}: unterminated double-quoted value")


def _split_value(rest: str, line_no: int) -> tuple[str, str]:
    """Return ``(value, comment)`` for the text after ``=``."""
    if rest.startswith('"'):
        value, tail = _split_double_quoted(rest, line_no)
    elif rest.startswith("'"):
        close = rest.find("'", 1)
        if close < 0:
            raise ValueError(f"line {line_no}: unterminated single-quoted value")
        value, tail = rest[1:close], rest[close + 1 :]
    else:
        match = re.search(r"(?:^|\s)#", rest)
        if match is None:
            return rest.strip(), ""
        return rest[: match.start()].strip(), rest[match.end() :]
    tail = tail.strip()
    if tail and not tail.startswith("#"):
        raise ValueError(f"line {line_no}: unexpected text after quoted value")
    return value, tail[1:]


def parse_env_example(text: str) -> dict[str, EnvEntry]:
    """Parse ``.env.example`` text into entries keyed by name, in file order.

    Raises:
        ValueError: For a malformed line, an invalid key, an unterminated
            quote, an unknown ``# type:`` annotation or a duplicate key.
    """
    entries: dict[str, EnvEntry] = {}
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _ENTRY.match(line)
        if match is None or not _KEY.fullmatch(match.group(1)):
            raise ValueError(f"line {line_no}: expected KEY=value")
        key = match.group(1)
        if key in entries:
            raise ValueError(f"line {line_no}: duplicate key {key!r}")
        value, comment = _split_value(match.group(2), line_no)
        annotation = _TYPE_ANNOTATION.search(comment)
        value_type = annotation.group(1).lower() if annotation else None
        if value_type is not None and value_type not in TYPES:
            raise ValueError(f"line {line_no}: unknown type {value_type!r} for {key!r}")
        entries[key] = EnvEntry(
            key=key,
            default=value,
            type=value_type,
            required=_OPTIONAL.search(comment) is None,
            line=line_no,
        )
    return entries


def _matches_type(value: str, value_type: str | None) -> bool:
    if value_type == "int":
        return _INT.fullmatch(value.strip()) is not None
    if value_type == "bool":
        return value.strip().lower() in _BOOLS
    if value_type == "url":
        parts = urlsplit(value.strip())
        return bool(parts.scheme) and bool(parts.netloc)
    if value_type == "secret":
        return value != ""
    return True


def check_env_contract(
    spec: Mapping[str, EnvEntry] | str, env: Mapping[str, str]
) -> list[EnvDiagnostic]:
    """Compare ``env`` with ``spec`` and return sorted diagnostics.

    Args:
        spec: Entries from :func:`parse_env_example`, or ``.env.example`` text.
        env: The candidate runtime mapping, e.g. ``os.environ``.

    Returns:
        Diagnostics sorted by kind (:data:`KINDS` order) then key; an empty
        list means ``env`` satisfies the contract.

    Raises:
        TypeError: When a key or value in ``env`` is not a string.
    """
    entries = parse_env_example(spec) if isinstance(spec, str) else spec
    for key, value in env.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("environment keys and values must be strings")
    diagnostics: list[EnvDiagnostic] = []
    for key, entry in entries.items():
        if key not in env:
            if entry.required:
                diagnostics.append(
                    EnvDiagnostic(MISSING, key, f"{key}: required key is missing")
                )
            continue
        value = env[key]
        if not _matches_type(value, entry.type):
            shown = MASK if entry.secret else repr(value)
            diagnostics.append(
                EnvDiagnostic(
                    TYPE_MISMATCH, key, f"{key}: expected {entry.type}, got {shown}"
                )
            )
    for key in env:
        if key not in entries:
            diagnostics.append(
                EnvDiagnostic(EXTRA, key, f"{key}: key is not documented in .env.example")
            )
    return sorted(diagnostics, key=lambda item: (_KIND_ORDER[item.kind], item.key))


def format_diagnostics(diagnostics: list[EnvDiagnostic]) -> str:
    """Render diagnostics one per line as ``kind: message``."""
    return "\n".join(f"{item.kind}: {item.message}" for item in diagnostics)
