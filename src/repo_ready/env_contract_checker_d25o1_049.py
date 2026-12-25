"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` reads the
contract text and :func:`check_env_contract` validates a candidate mapping
(for example ``os.environ``) against it, returning sorted
:class:`EnvDiagnostic` records.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Entries are ``KEY=VALUE`` with an optional ``export`` prefix.  Keys match
  ``[A-Za-z_][A-Za-z0-9_]*``.
- Values may be unquoted (ending at a ``#`` that starts the value or follows
  whitespace, which begins an inline comment), single-quoted
  (taken literally) or double-quoted (supporting ``\\"``, ``\\\\`` and ``\\n``
  escapes).  A ``#`` inside quotes is part of the value.
- An inline comment may carry ``type: int``, ``type: bool``, ``type: url``,
  ``type: secret`` or ``type: str`` (the default), and the word ``optional``
  to mark the key as not required: ``PORT=8080  # type: int, optional``.

Malformed lines, duplicate keys and unknown types raise :class:`ValueError`
naming the line number but never the line's value.

Diagnostics
-----------
Each diagnostic has a ``kind`` (one of :data:`KINDS`), the ``key`` and a
``message``.  ``missing`` reports a required key absent from the candidate,
``extra`` a candidate key the contract does not document, and
``type_mismatch`` a value that does not match its annotated type.  Values of
``secret``-typed keys and of keys with a sensitive name (see
:func:`is_sensitive_key`) are replaced by :data:`MASK` in every message; extra
keys never include their value at all.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any
from urllib.parse import urlsplit

__all__ = [
    "EXTRA",
    "KINDS",
    "MASK",
    "MISSING",
    "TYPE_MISMATCH",
    "TYPES",
    "EnvDiagnostic",
    "EnvEntry",
    "check_env_contract",
    "format_diagnostics",
    "is_sensitive_key",
    "mask_value",
    "parse_env_example",
]

#: Diagnostic kinds, in report order.
MISSING = "missing"
EXTRA = "extra"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING, EXTRA, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Supported type annotations.
TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")

#: Replacement for every masked value; it does not reveal the value's length.
MASK = "<redacted>"

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_ENTRY = re.compile(r"^(?:export\s+)?([^=\s]+)\s*=\s*(.*)$")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z_]+)")
_OPTIONAL = re.compile(r"\boptional\b", re.IGNORECASE)
_SENSITIVE_NAME = re.compile(
    r"(?:^|_)(?:SECRET|PASSWORD|PASSWD|PWD|TOKEN|CREDENTIALS?|AUTH|"
    r"(?:API|PRIVATE|ACCESS|SECRET|SIGNING|ENCRYPTION)_?KEY)(?:_|$)"
)
_INT = re.compile(r"[+-]?\d+")
_BOOLS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_DOUBLE_QUOTE_ESCAPES = {'"': '"', "\\": "\\", "n": "\n"}


@dataclass(frozen=True)
class EnvEntry:
    """One documented key of a ``.env.example`` file."""

    key: str
    type: str = "str"
    required: bool = True
    line: int = 0
    # Example values may hold secrets, so keep them out of ``repr``.
    default: str = field(default="", repr=False)

    @property
    def sensitive(self) -> bool:
        """Whether values of this key must be masked in diagnostics."""
        return self.type == "secret" or is_sensitive_key(self.key)


@dataclass(frozen=True)
class EnvDiagnostic:
    """One result of :func:`check_env_contract`."""

    kind: str
    key: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def is_sensitive_key(key: str) -> bool:
    """Whether ``key`` names a credential (``DB_PASSWORD``, ``API_KEY``, ``GITHUB_TOKEN``...)."""
    return _SENSITIVE_NAME.search(key.upper()) is not None


def mask_value(value: str, sensitive: bool) -> str:
    """Return ``value`` quoted for a diagnostic, or :data:`MASK` when ``sensitive``."""
    return MASK if sensitive else repr(value)


def _parse_double_quoted(body: str, line_no: int) -> tuple[str, str]:
    """Return ``(value, rest)`` for text following an opening ``"``."""
    chars: list[str] = []
    index = 0
    while index < len(body):
        char = body[index]
        if char == '"':
            return "".join(chars), body[index + 1 :]
        if char == "\\" and index + 1 < len(body):
            escaped = body[index + 1]
            chars.append(_DOUBLE_QUOTE_ESCAPES.get(escaped, "\\" + escaped))
            index += 2
            continue
        chars.append(char)
        index += 1
    raise ValueError(f"line {line_no}: unterminated double-quoted value")


def _split_value(raw: str, line_no: int) -> tuple[str, str]:
    """Return ``(value, inline_comment)`` for the text after ``=``."""
    if raw.startswith('"'):
        value, rest = _parse_double_quoted(raw[1:], line_no)
    elif raw.startswith("'"):
        close = raw.find("'", 1)
        if close < 0:
            raise ValueError(f"line {line_no}: unterminated single-quoted value")
        value, rest = raw[1:close], raw[close + 1 :]
    else:
        match = re.search(r"(?:^|\s)#", raw)
        if match is None:
            return raw.strip(), ""
        return raw[: match.start()].strip(), raw[match.end() :]
    rest = rest.strip()
    if rest and not rest.startswith("#"):
        raise ValueError(f"line {line_no}: unexpected text after quoted value")
    return value, rest[1:]


def parse_env_example(text: str) -> dict[str, EnvEntry]:
    """Parse ``.env.example`` text into entries keyed by name, in file order.

    Raises:
        ValueError: On a malformed line, invalid or duplicate key, unterminated
            quote or unknown type annotation.
    """
    entries: dict[str, EnvEntry] = {}
    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _ENTRY.match(stripped)
        if match is None:
            raise ValueError(f"line {line_no}: expected KEY=VALUE")
        key, raw = match.groups()
        if _KEY.fullmatch(key) is None:
            raise ValueError(f"line {line_no}: invalid key {key!r}")
        if key in entries:
            raise ValueError(f"line {line_no}: duplicate key {key!r}")
        value, comment = _split_value(raw, line_no)
        annotation = _TYPE_ANNOTATION.search(comment)
        type_name = annotation.group(1).lower() if annotation else "str"
        if type_name not in TYPES:
            raise ValueError(f"line {line_no}: unknown type {type_name!r} for key {key!r}")
        entries[key] = EnvEntry(
            key=key,
            type=type_name,
            required=_OPTIONAL.search(comment) is None,
            line=line_no,
            default=value,
        )
    return entries


def _type_error(type_name: str, value: str) -> str | None:
    """Return why ``value`` is not a valid ``type_name``, or ``None`` when it is."""
    if type_name == "int" and _INT.fullmatch(value.strip()) is None:
        return "expected an integer"
    if type_name == "bool" and value.strip().lower() not in _BOOLS:
        return "expected a boolean (true/false, 1/0, yes/no, on/off)"
    if type_name == "url":
        parts = urlsplit(value.strip())
        if not parts.scheme or not parts.netloc:
            return "expected a URL with a scheme and host"
    if type_name == "secret" and not value:
        return "expected a non-empty secret"
    return None


def check_env_contract(
    contract: str | Mapping[str, EnvEntry], candidate: Mapping[str, str]
) -> list[EnvDiagnostic]:
    """Validate ``candidate`` against ``contract``.

    Args:
        contract: ``.env.example`` text or entries from :func:`parse_env_example`.
        candidate: The runtime environment, mapping keys to string values.

    Returns:
        Diagnostics sorted by kind in :data:`KINDS` order, then key.  An empty
        list means the candidate satisfies the contract.

    Raises:
        TypeError: When a candidate key or value is not a string.
        ValueError: When ``contract`` text cannot be parsed.
    """
    entries = parse_env_example(contract) if isinstance(contract, str) else contract
    diagnostics: list[EnvDiagnostic] = []
    for key, value in candidate.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("candidate keys and values must be strings")
        entry = entries.get(key)
        if entry is None:
            diagnostics.append(
                EnvDiagnostic(EXTRA, key, f"{key} is set but not documented in .env.example")
            )
            continue
        reason = _type_error(entry.type, value)
        if reason is not None:
            shown = mask_value(value, entry.sensitive)
            diagnostics.append(
                EnvDiagnostic(TYPE_MISMATCH, key, f"{key} has type {entry.type}: {reason}, got {shown}")
            )
    for key, entry in entries.items():
        if entry.required and key not in candidate:
            diagnostics.append(EnvDiagnostic(MISSING, key, f"{key} is required but not set"))
    return sorted(diagnostics, key=lambda item: (_KIND_ORDER[item.kind], item.key))


def format_diagnostics(diagnostics: list[EnvDiagnostic]) -> str:
    """Render diagnostics as one ``kind: message`` line each."""
    return "\n".join(f"{item.kind}: {item.message}" for item in diagnostics)
