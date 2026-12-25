"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` reads the
contract text and :func:`check_env_contract` compares a candidate mapping (for
example ``os.environ``) with it, returning sorted :class:`EnvDiagnostic` items.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Every other line is ``KEY=VALUE``, optionally prefixed with ``export``.
  ``KEY`` must match ``[A-Za-z_][A-Za-z0-9_]*``.
- ``VALUE`` may be wrapped in single or double quotes; a ``#`` inside quotes is
  part of the value.  In an unquoted value, a ``#`` at its start or preceded
  by whitespace starts an inline comment (``KEY=  # type: url`` is empty).
- An inline comment may annotate the type: ``PORT=8080  # type: int``.  Known
  types are :data:`TYPES` (``str`` when unannotated).  Adding the word
  ``optional`` (``# type: url, optional``) makes the key optional; every other
  documented key is required.

Malformed lines, duplicate keys and unknown types raise :class:`ValueError`
naming the line number.

Diagnostics
-----------
``missing`` (a required key is absent), ``extra`` (a key the contract does not
document) and ``type_mismatch`` (a value does not match its annotated type).
Diagnostics are sorted by kind in :data:`KINDS` order, then key.  Values of
keys annotated ``secret`` or with a sensitive name (see :func:`is_sensitive`)
are replaced by :data:`MASK` in every message, so raw secrets never appear.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit

__all__ = [
    "EXTRA",
    "KINDS",
    "MASK",
    "MISSING",
    "TYPES",
    "TYPE_MISMATCH",
    "EnvDiagnostic",
    "EnvEntry",
    "check_env_contract",
    "format_diagnostics",
    "is_sensitive",
    "parse_env_example",
]

MISSING = "missing"
EXTRA = "extra"
TYPE_MISMATCH = "type_mismatch"
#: Diagnostic kinds, in report order.
KINDS: tuple[str, ...] = (MISSING, EXTRA, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")
#: Fixed replacement for sensitive values; it does not reveal their length.
MASK = "****"

_LINE = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z_]+)")
_OPTIONAL = re.compile(r"\boptional\b", re.IGNORECASE)
_SENSITIVE_NAME = re.compile(
    r"SECRET|PASSWORD|PASSWD|PWD|TOKEN|API_?KEY|PRIVATE|CREDENTIAL|AUTH|SESSION|SALT",
    re.IGNORECASE,
)
_INT = re.compile(r"^[+-]?\d+$")
_BOOLS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})


@dataclass(frozen=True)
class EnvEntry:
    """One documented key.  ``example`` is excluded from ``repr`` as it may hold a secret."""

    name: str
    type: str = "str"
    required: bool = True
    line: int = 0
    example: str = field(default="", repr=False)


@dataclass(frozen=True)
class EnvDiagnostic:
    """One contract violation; ``message`` never contains a sensitive value."""

    kind: str
    key: str
    message: str


def _split_value(raw: str, line_number: int) -> tuple[str, str]:
    """Return ``(value, comment)`` for the text after ``=``."""
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        quote = raw[0]
        end = raw.find(quote, 1)
        if end < 0:
            raise ValueError(f"line {line_number}: unterminated quoted value")
        rest = raw[end + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise ValueError(f"line {line_number}: unexpected text after quoted value")
        return raw[1:end], rest[1:].strip()
    match = re.search(r"(?:^|\s)#", raw)
    if match is None:
        return raw, ""
    return raw[: match.start()].strip(), raw[match.end() :].strip()


def parse_env_example(text: str) -> dict[str, EnvEntry]:
    """Parse ``.env.example`` text into entries keyed by name, in file order."""
    entries: dict[str, EnvEntry] = {}
    for line_number, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE.match(stripped)
        if match is None:
            raise ValueError(f"line {line_number}: expected KEY=VALUE")
        name = match.group(1)
        if name in entries:
            raise ValueError(f"line {line_number}: duplicate key {name!r}")
        value, comment = _split_value(match.group(2), line_number)
        annotation = _TYPE_ANNOTATION.search(comment)
        type_name = annotation.group(1).lower() if annotation else "str"
        if type_name not in TYPES:
            raise ValueError(f"line {line_number}: unknown type {type_name!r} for {name!r}")
        entries[name] = EnvEntry(
            name=name,
            type=type_name,
            required=_OPTIONAL.search(comment) is None,
            line=line_number,
            example=value,
        )
    return entries


def is_sensitive(key: str, entry: EnvEntry | None = None) -> bool:
    """Whether the value of ``key`` must be masked: secret-typed or sensitive-named."""
    return (entry is not None and entry.type == "secret") or bool(_SENSITIVE_NAME.search(key))


def _matches_type(value: str, type_name: str) -> bool:
    if type_name == "int":
        return bool(_INT.match(value.strip()))
    if type_name == "bool":
        return value.strip().lower() in _BOOLS
    if type_name == "url":
        parts = urlsplit(value.strip())
        return bool(parts.scheme and parts.netloc)
    if type_name == "secret":
        return bool(value)
    return True


def _shown(key: str, value: str, entry: EnvEntry | None) -> str:
    return MASK if is_sensitive(key, entry) else repr(value)


def check_env_contract(
    contract: Mapping[str, EnvEntry] | str, env: Mapping[str, str]
) -> list[EnvDiagnostic]:
    """Compare ``env`` with ``contract`` (parsed entries or raw ``.env.example`` text).

    Raises:
        TypeError: When a value in ``env`` is not a string.
        ValueError: When raw contract text is malformed.
    """
    entries = parse_env_example(contract) if isinstance(contract, str) else contract
    diagnostics: list[EnvDiagnostic] = []
    for key, entry in entries.items():
        if key not in env:
            if entry.required:
                diagnostics.append(
                    EnvDiagnostic(MISSING, key, f"{key}: required key is missing")
                )
            continue
        value = env[key]
        if not isinstance(value, str):
            raise TypeError(f"{key}: value must be a string, got {type(value).__name__}")
        if not _matches_type(value, entry.type):
            diagnostics.append(
                EnvDiagnostic(
                    TYPE_MISMATCH,
                    key,
                    f"{key}: expected {entry.type}, got {_shown(key, value, entry)}",
                )
            )
    for key in env:
        if key not in entries:
            diagnostics.append(
                EnvDiagnostic(EXTRA, key, f"{key}: key is not documented in .env.example")
            )
    return sorted(diagnostics, key=lambda item: (_KIND_ORDER[item.kind], item.key))


def format_diagnostics(diagnostics: list[EnvDiagnostic]) -> str:
    """Render diagnostics one per line, prefixed by kind."""
    return "\n".join(f"[{item.kind}] {item.message}" for item in diagnostics)
