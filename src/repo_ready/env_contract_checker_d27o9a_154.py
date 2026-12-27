"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` reads the
text of a ``.env.example`` file into :class:`EnvEntry` records and
:func:`check_env_contract` compares a candidate mapping (for example
``os.environ``) with them, returning a sorted list of :class:`EnvDiagnostic`.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- ``KEY=value`` and ``export KEY=value`` declare a key.  Values may be bare,
  ``"double quoted"`` (``\\"``, ``\\\\`` and ``\\n`` escapes) or
  ``'single quoted'`` (literal); ``#`` inside quotes is part of the value.
- A trailing comment (``#`` preceded by whitespace, or directly after ``=``)
  may carry annotations: ``# type: int``, ``bool``, ``url`` or ``secret``
  declare the value type (default ``str``), and the word ``optional`` marks
  the key as not required.  Every other key is required.

Diagnostics
-----------
Kinds are :data:`MISSING_KEY` (a required key is absent), :data:`EXTRA_KEY`
(the candidate holds a key the contract does not document) and
:data:`TYPE_MISMATCH` (a value does not parse as its declared type).  The
value of a ``secret``-typed key or a key with a sensitive name (see
:data:`SENSITIVE_NAME`) is replaced by :data:`MASK` everywhere it is reported,
so raw secrets never appear in diagnostics.  Parse errors name the line number
only and never echo line content.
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
    "SENSITIVE_NAME",
    "TYPE_MISMATCH",
    "TYPES",
    "EnvDiagnostic",
    "EnvEntry",
    "check_env_contract",
    "format_diagnostics",
    "is_sensitive_name",
    "parse_env_example",
]

MISSING_KEY = "missing_key"
EXTRA_KEY = "extra_key"
TYPE_MISMATCH = "type_mismatch"
#: Diagnostic kinds, in report order.
KINDS: tuple[str, ...] = (MISSING_KEY, EXTRA_KEY, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Supported value types; ``str`` is the default when no annotation is given.
TYPES: frozenset[str] = frozenset({"str", "int", "bool", "url", "secret"})
#: Replacement shown instead of a sensitive value.
MASK = "******"
#: Key names whose values are always masked, whatever their declared type.
SENSITIVE_NAME = re.compile(
    r"SECRET|PASSWORD|PASSWD|PASSPHRASE|TOKEN|API_?KEY|PRIVATE|CREDENTIAL|AUTH|DSN|SALT",
    re.IGNORECASE,
)

_ASSIGNMENT = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z]+)")
_OPTIONAL = re.compile(r"\boptional\b", re.IGNORECASE)
_INLINE_COMMENT = re.compile(r"(?:^|\s)#")
_INT = re.compile(r"^[+-]?\d+$")
_BOOLS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n"}


@dataclass(frozen=True)
class EnvEntry:
    """One key documented in a ``.env.example`` file."""

    name: str
    default: str
    type: str = "str"
    required: bool = True
    line: int = 0

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvDiagnostic:
    """One problem found by :func:`check_env_contract`.

    ``value`` is the reported candidate value: :data:`MASK` for sensitive
    keys, ``""`` for missing keys.
    """

    kind: str
    key: str
    message: str
    value: str = ""


def is_sensitive_name(name: str) -> bool:
    return SENSITIVE_NAME.search(name) is not None


def _parse_double_quoted(body: str, line_no: int) -> tuple[str, str]:
    """Return ``(value, rest)`` for text following an opening ``"``."""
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
    raise ValueError(f"line {line_no}: unterminated double-quoted value")


def _split_value(raw: str, line_no: int) -> tuple[str, str]:
    """Return ``(value, comment)`` for the text after ``=``."""
    if raw.startswith('"'):
        value, rest = _parse_double_quoted(raw[1:], line_no)
    elif raw.startswith("'"):
        close = raw.find("'", 1)
        if close < 0:
            raise ValueError(f"line {line_no}: unterminated single-quoted value")
        value, rest = raw[1:close], raw[close + 1 :]
    else:
        match = _INLINE_COMMENT.search(raw)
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
        ValueError: On a malformed line, an unknown ``type:`` annotation or a
            duplicated key.  Messages name the line number, never its content.
    """
    entries: dict[str, EnvEntry] = {}
    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _ASSIGNMENT.match(stripped)
        if match is None:
            raise ValueError(f"line {line_no}: expected KEY=value")
        name = match.group(1)
        if name in entries:
            raise ValueError(f"line {line_no}: duplicate key {name!r}")
        value, comment = _split_value(match.group(2), line_no)
        type_match = _TYPE_ANNOTATION.search(comment)
        value_type = type_match.group(1).lower() if type_match else "str"
        if value_type not in TYPES:
            raise ValueError(f"line {line_no}: unknown type {value_type!r} for key {name!r}")
        entries[name] = EnvEntry(
            name=name,
            default=value,
            type=value_type,
            required=_OPTIONAL.search(comment) is None,
            line=line_no,
        )
    return entries


def _matches_type(value: str, value_type: str) -> bool:
    if value_type == "int":
        return _INT.match(value.strip()) is not None
    if value_type == "bool":
        return value.strip().lower() in _BOOLS
    if value_type == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return False
        return bool(parts.scheme and parts.netloc)
    if value_type == "secret":
        return value != ""
    return True


def check_env_contract(
    contract: str | Mapping[str, EnvEntry], candidate: Mapping[str, str]
) -> list[EnvDiagnostic]:
    """Validate ``candidate`` against ``contract``.

    Args:
        contract: ``.env.example`` text or the result of
            :func:`parse_env_example`.
        candidate: The runtime mapping of key to string value.

    Returns:
        Diagnostics sorted by kind (in :data:`KINDS` order), then key.
    """
    entries = parse_env_example(contract) if isinstance(contract, str) else contract
    diagnostics: list[EnvDiagnostic] = []
    for name, entry in entries.items():
        if name not in candidate:
            if entry.required:
                diagnostics.append(
                    EnvDiagnostic(MISSING_KEY, name, f"required key {name!r} is missing")
                )
            continue
        value = candidate[name]
        if _matches_type(value, entry.type):
            continue
        shown = MASK if entry.sensitive else value
        diagnostics.append(
            EnvDiagnostic(
                TYPE_MISMATCH,
                name,
                f"key {name!r} expects type {entry.type} but got {shown!r}",
                shown,
            )
        )
    for name in candidate:
        if name in entries:
            continue
        shown = MASK if is_sensitive_name(name) else candidate[name]
        diagnostics.append(
            EnvDiagnostic(
                EXTRA_KEY,
                name,
                f"key {name!r} is not documented in .env.example (value {shown!r})",
                shown,
            )
        )
    return sorted(diagnostics, key=lambda item: (_KIND_ORDER[item.kind], item.key))


def format_diagnostics(diagnostics: list[EnvDiagnostic]) -> str:
    """Render diagnostics as ``kind: message`` lines (already masked)."""
    return "\n".join(f"{item.kind}: {item.message}" for item in diagnostics)
