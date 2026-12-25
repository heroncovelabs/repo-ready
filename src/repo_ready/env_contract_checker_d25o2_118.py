"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic: the same inputs always produce the
same diagnostics in the same order, and no value is ever read from
:data:`os.environ` implicitly.

The ``.env.example`` format
---------------------------
- blank lines and lines starting with ``#`` are ignored;
- each entry is ``KEY=VALUE`` with an optional leading ``export``;
- values may be single- or double-quoted; double-quoted values honour the
  escapes ``\\"``, ``\\\\``, ``\\n`` and ``\\t``.  An unquoted value ends at the
  first ``#`` preceded by whitespace (or at a leading ``#``);
- the trailing comment may carry a type annotation ``# type: <type>`` where
  ``<type>`` is one of ``str`` (the default), ``int``, ``bool``, ``url`` or
  ``secret``, and the word ``optional`` marks the key as not required, for
  example ``PORT=8080  # type: int, optional``.

Malformed lines, duplicate keys and unknown types raise :class:`ValueError`
naming the offending line number.

Diagnostics
-----------
:func:`check_env_contract` returns :class:`EnvDiagnostic` entries sorted by key
then kind:

- ``missing``: a required key is absent from the candidate mapping;
- ``extra``: the candidate defines a key the contract does not document;
- ``type_mismatch``: a value does not parse as the annotated type.

Values of ``secret``-typed keys and of keys with a sensitive-looking name (such
as ``DB_PASSWORD`` or ``API_TOKEN``) are replaced by :data:`MASK` in every
diagnostic, so raw secrets never reach logs or reports.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping
from urllib.parse import urlsplit

MASK = "****"

TYPES = ("str", "int", "bool", "url", "secret")

SENSITIVE_NAME_PARTS = frozenset(
    {
        "APIKEY",
        "AUTH",
        "CREDENTIAL",
        "CREDENTIALS",
        "DSN",
        "KEY",
        "PASS",
        "PASSWD",
        "PASSWORD",
        "PRIVATE",
        "PWD",
        "SECRET",
        "TOKEN",
    }
)

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_ENTRY_RE = re.compile(r"(?:export\s+)?([^=\s]+)\s*=\s*(.*)")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?\d+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n", "t": "\t"}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key of a ``.env.example`` file."""

    name: str
    type: str = "str"
    required: bool = True
    default: str = field(default="", repr=False)
    line: int = 0

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvDiagnostic:
    """One contract violation; ``value`` is already masked when sensitive."""

    key: str
    kind: str
    message: str
    value: str | None = None

    def format(self) -> str:
        return f"{self.kind}: {self.key}: {self.message}"


def is_sensitive_name(name: str) -> bool:
    """Return whether ``name`` looks like it holds a credential."""
    return any(part in SENSITIVE_NAME_PARTS for part in name.upper().split("_"))


def mask_value(name: str, value: str, spec: EnvVarSpec | None = None) -> str:
    """Return ``value`` unless the key is secret-typed or sensitive-named."""
    if (spec is not None and spec.sensitive) or is_sensitive_name(name):
        return MASK
    return value


def _split_value(raw: str, lineno: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, comment)``."""
    if raw[:1] in ("'", '"'):
        quote = raw[0]
        chars: list[str] = []
        index = 1
        while index < len(raw):
            char = raw[index]
            if char == quote:
                break
            if quote == '"' and char == "\\" and index + 1 < len(raw):
                index += 1
                chars.append(_ESCAPES.get(raw[index], "\\" + raw[index]))
            else:
                chars.append(char)
            index += 1
        else:
            raise ValueError(f"line {lineno}: unterminated {quote} quoted value")
        rest = raw[index + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise ValueError(f"line {lineno}: unexpected text after quoted value")
        return "".join(chars), rest[1:]
    match = re.search(r"(?:^|\s)#", raw)
    if match is None:
        return raw.strip(), ""
    return raw[: match.start()].strip(), raw[match.end() :]


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order."""
    specs: dict[str, EnvVarSpec] = {}
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        entry = _ENTRY_RE.fullmatch(stripped)
        if entry is None or not _KEY_RE.fullmatch(entry.group(1)):
            raise ValueError(f"line {lineno}: expected KEY=VALUE")
        name = entry.group(1)
        if name in specs:
            raise ValueError(f"line {lineno}: duplicate key {name}")
        default, comment = _split_value(entry.group(2), lineno)
        type_match = _TYPE_RE.search(comment)
        var_type = type_match.group(1).lower() if type_match else "str"
        if var_type not in TYPES:
            raise ValueError(f"line {lineno}: unknown type {var_type!r} for {name}")
        specs[name] = EnvVarSpec(
            name=name,
            type=var_type,
            required=_OPTIONAL_RE.search(comment) is None,
            default=default,
            line=lineno,
        )
    return specs


def load_env_example(path: str | Path) -> dict[str, EnvVarSpec]:
    """Read and parse a ``.env.example`` file."""
    return parse_env_example(Path(path).read_text(encoding="utf-8"))


def value_matches_type(value: str, var_type: str) -> bool:
    """Return whether ``value`` is a valid instance of ``var_type``."""
    if var_type == "int":
        return _INT_RE.fullmatch(value.strip()) is not None
    if var_type == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if var_type == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return False
        return bool(parts.scheme and parts.netloc)
    return True


def check_env_contract(
    specs: Mapping[str, EnvVarSpec],
    env: Mapping[str, str],
    *,
    allow_extra: bool = False,
) -> list[EnvDiagnostic]:
    """Validate ``env`` against ``specs`` and return sorted diagnostics.

    ``allow_extra`` suppresses ``extra`` diagnostics, which is useful when
    ``env`` is a full process environment rather than a dedicated mapping.
    """
    diagnostics: list[EnvDiagnostic] = []
    for name, spec in specs.items():
        if name not in env:
            if spec.required:
                diagnostics.append(
                    EnvDiagnostic(name, "missing", "required key is not set")
                )
            continue
        value = env[name]
        if not isinstance(value, str):
            raise TypeError(f"value for {name} must be a string")
        if not value_matches_type(value, spec.type):
            shown = mask_value(name, value, spec)
            diagnostics.append(
                EnvDiagnostic(
                    name,
                    "type_mismatch",
                    f"expected {spec.type}, got {shown!r}",
                    shown,
                )
            )
    if not allow_extra:
        for name in env:
            if name not in specs:
                diagnostics.append(
                    EnvDiagnostic(name, "extra", "key is not documented in .env.example")
                )
    return sorted(diagnostics, key=lambda diag: (diag.key, diag.kind))


def format_diagnostics(diagnostics: list[EnvDiagnostic]) -> str:
    """Render diagnostics one per line; no diagnostics render as ``""``."""
    return "\n".join(diag.format() for diag in diagnostics)
