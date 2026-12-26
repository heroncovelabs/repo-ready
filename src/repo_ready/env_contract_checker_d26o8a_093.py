"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` reads the
contract and :func:`check_env_contract` compares a candidate mapping with it,
returning a sorted list of :class:`EnvDiagnostic`.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Each entry is ``KEY=VALUE``, optionally prefixed with ``export``.
- ``VALUE`` may be single- or double-quoted; a ``#`` inside quotes is part of
  the value.  An unquoted value ends at the first ``#`` preceded by
  whitespace, so ``COLOR=#fff`` keeps its value.
- The trailing comment may annotate the entry: ``# type: int``, ``bool``,
  ``url`` or ``secret``, and the word ``optional`` marks the key as not
  required, e.g. ``PORT=8080  # type: int optional``.  A ``secret`` value
  must be non-empty; untyped values accept any string.

Malformed lines, unknown types and duplicate keys raise :class:`ValueError`
naming the line number but never the value.

Diagnostics
-----------
``missing`` (a required key is absent), ``extra`` (a candidate key is not
documented) and ``type_mismatch`` (a value does not match its annotation).
Diagnostics are sorted by kind in :data:`KINDS` order, then key.  The value of
any ``secret``-typed key or any key whose name looks sensitive (password,
token, API key, ...) is replaced by :data:`MASK`; raw values of such keys are
never stored in a diagnostic.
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
    "EnvDiagnostic",
    "EnvEntry",
    "check_env_contract",
    "format_diagnostics",
    "is_sensitive_name",
    "parse_env_example",
]

MISSING = "missing"
EXTRA = "extra"
TYPE_MISMATCH = "type_mismatch"
#: Diagnostic kinds, in report order.
KINDS: tuple[str, ...] = (MISSING, EXTRA, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

TYPES: tuple[str, ...] = ("int", "bool", "url", "secret")
#: Fixed-width replacement so the mask does not leak the value length.
MASK = "******"

_LINE = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)$")
_INLINE_COMMENT = re.compile(r"\s#")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z]+)")
_OPTIONAL = re.compile(r"\boptional\b", re.IGNORECASE)
_SENSITIVE_NAME = re.compile(
    r"SECRET|PASSWORD|PASSWD|PASSPHRASE|TOKEN|API_?KEY|PRIVATE_?KEY|ACCESS_?KEY|CREDENTIAL|AUTH",
    re.IGNORECASE,
)
_INT = re.compile(r"^[+-]?\d+$")
_BOOLS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})


@dataclass(frozen=True)
class EnvEntry:
    """One documented key from ``.env.example``."""

    name: str
    default: str
    type: str | None
    required: bool
    line: int

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvDiagnostic:
    """One problem found by :func:`check_env_contract`.

    ``value`` is the offending candidate value for display: :data:`MASK` for
    sensitive keys, ``""`` when there is no value (``missing``).
    """

    kind: str
    key: str
    value: str
    message: str


def is_sensitive_name(name: str) -> bool:
    """Whether ``name`` looks like it holds a credential."""
    return _SENSITIVE_NAME.search(name) is not None


def _split_value(raw: str, line_no: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, comment)``."""
    stripped = raw.lstrip()
    if stripped[:1] in ("'", '"'):
        quote = stripped[0]
        end = stripped.find(quote, 1)
        if end < 0:
            raise ValueError(f"line {line_no}: unterminated quoted value")
        rest = stripped[end + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise ValueError(f"line {line_no}: unexpected text after quoted value")
        return stripped[1:end], rest[1:]
    value, *comment = _INLINE_COMMENT.split(raw, maxsplit=1)
    return value.strip(), comment[0] if comment else ""


def parse_env_example(text: str) -> tuple[EnvEntry, ...]:
    """Parse ``.env.example`` text into entries, in file order."""
    entries: list[EnvEntry] = []
    seen: set[str] = set()
    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE.match(stripped)
        if match is None:
            raise ValueError(f"line {line_no}: expected KEY=VALUE")
        name, raw = match.groups()
        if name in seen:
            raise ValueError(f"line {line_no}: duplicate key {name!r}")
        seen.add(name)
        value, comment = _split_value(raw, line_no)
        type_match = _TYPE_ANNOTATION.search(comment)
        type_name = type_match.group(1).lower() if type_match else None
        if type_name is not None and type_name not in TYPES:
            raise ValueError(f"line {line_no}: unknown type {type_name!r} for {name!r}")
        required = _OPTIONAL.search(comment) is None
        entries.append(EnvEntry(name, value, type_name, required, line_no))
    return tuple(entries)


def _matches_type(value: str, type_name: str | None) -> bool:
    if type_name == "int":
        return _INT.match(value.strip()) is not None
    if type_name == "bool":
        return value.strip().lower() in _BOOLS
    if type_name == "url":
        parts = urlsplit(value.strip())
        return bool(parts.scheme and parts.netloc)
    if type_name == "secret":
        return bool(value.strip())
    return True


def _display(value: str, sensitive: bool) -> str:
    return MASK if sensitive else value


def check_env_contract(
    contract: str | tuple[EnvEntry, ...] | list[EnvEntry],
    candidate: Mapping[str, str],
) -> list[EnvDiagnostic]:
    """Compare ``candidate`` with ``contract`` (``.env.example`` text or entries)."""
    entries = parse_env_example(contract) if isinstance(contract, str) else tuple(contract)
    documented = {entry.name: entry for entry in entries}
    diagnostics: list[EnvDiagnostic] = []
    for entry in entries:
        if entry.name not in candidate:
            if entry.required:
                diagnostics.append(
                    EnvDiagnostic(MISSING, entry.name, "", f"required key {entry.name!r} is missing")
                )
            continue
        value = candidate[entry.name]
        if not _matches_type(value, entry.type):
            shown = _display(value, entry.sensitive)
            diagnostics.append(
                EnvDiagnostic(
                    TYPE_MISMATCH,
                    entry.name,
                    shown,
                    f"key {entry.name!r} expects {entry.type}, got {shown!r}",
                )
            )
    for key in candidate:
        if key not in documented:
            shown = _display(candidate[key], is_sensitive_name(key))
            diagnostics.append(
                EnvDiagnostic(
                    EXTRA,
                    key,
                    shown,
                    f"key {key!r} is not documented in .env.example (value {shown!r})",
                )
            )
    return sorted(diagnostics, key=lambda item: (_KIND_ORDER[item.kind], item.key))


def format_diagnostics(diagnostics: list[EnvDiagnostic]) -> str:
    """Render diagnostics as ``kind: message`` lines."""
    return "\n".join(f"{item.kind}: {item.message}" for item in diagnostics)
