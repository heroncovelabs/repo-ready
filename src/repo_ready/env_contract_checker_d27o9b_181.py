"""Check a runtime environment mapping against a documented ``.env.example``.

Pure standard library and deterministic: the same inputs always produce the
same, sorted diagnostics.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Entries are ``KEY=value``, optionally prefixed with ``export``.  Keys must
  match ``[A-Za-z_][A-Za-z0-9_]*`` and may appear only once.
- Values may be unquoted (ending at the first `` #``), single-quoted (literal)
  or double-quoted (supporting ``\\n``, ``\\t``, ``\\"`` and ``\\\\`` escapes).
  A ``#`` inside quotes is part of the value.
- A trailing comment may carry a type annotation, ``# type: <type>``, where
  ``<type>`` is one of ``str``, ``int``, ``bool``, ``url`` or ``secret``.  A
  ``?`` suffix (``# type: int?``) marks the key optional; every other key is
  required.  Unannotated keys are ``str``.

Malformed lines, duplicate keys and unknown types raise :class:`ValueError`
naming the offending line number.

Validation and masking
----------------------
:func:`check_env_contract` reports ``missing`` (a required key is absent),
``extra`` (a key the example does not document) and ``type_mismatch`` (a value
that does not parse as its declared type).  Values only ever appear in
``type_mismatch`` messages, and the value of any key annotated ``secret`` or
whose name looks sensitive (see :func:`is_sensitive_name`) is replaced by
:data:`MASK`, so raw secrets never reach diagnostic output.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Sequence, Union
from urllib.parse import urlsplit

MASK = "***"

VALID_TYPES = ("str", "int", "bool", "url", "secret")

_SENSITIVE_TOKENS = frozenset(
    {
        "AUTH",
        "CREDENTIAL",
        "CREDENTIALS",
        "KEY",
        "PASS",
        "PASSWD",
        "PASSWORD",
        "PRIVATE",
        "PWD",
        "SALT",
        "SECRET",
        "TOKEN",
    }
)
_SENSITIVE_COMPACT = ("APIKEY", "PASSWORD", "PASSWD", "SECRET", "TOKEN")

_ENTRY_RE = re.compile(r"^(?:export\s+)?(?P<key>[A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?P<rest>.*)$")
_TYPE_RE = re.compile(r"\btype:\s*(?P<type>[A-Za-z]+)(?P<optional>\?)?", re.IGNORECASE)
_INT_RE = re.compile(r"^[+-]?\d+$")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_ESCAPES = {"n": "\n", "t": "\t"}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key from a ``.env.example`` file."""

    name: str
    type: str = "str"
    required: bool = True
    line: int = 0
    example: str = field(default="", repr=False)

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvDiagnostic:
    """A single contract violation; ``message`` never holds a sensitive value."""

    code: str
    key: str
    message: str

    def format(self) -> str:
        return f"{self.code}: {self.key}: {self.message}"


@dataclass(frozen=True)
class EnvContractReport:
    diagnostics: tuple[EnvDiagnostic, ...]

    @property
    def ok(self) -> bool:
        return not self.diagnostics

    def format(self) -> str:
        if self.ok:
            return "env contract OK"
        return "\n".join(diagnostic.format() for diagnostic in self.diagnostics)


def is_sensitive_name(name: str) -> bool:
    """Return whether ``name`` looks like it holds a secret (e.g. ``DB_PASSWORD``)."""
    upper = name.upper()
    if any(token in _SENSITIVE_TOKENS for token in upper.split("_")):
        return True
    return any(marker in upper.replace("_", "") for marker in _SENSITIVE_COMPACT)


def mask_value(spec_or_name: Union[EnvVarSpec, str], value: str) -> str:
    """Return ``value`` for display, replaced by :data:`MASK` when sensitive."""
    if isinstance(spec_or_name, EnvVarSpec):
        sensitive = spec_or_name.sensitive
    else:
        sensitive = is_sensitive_name(spec_or_name)
    return MASK if sensitive else value


def _parse_quoted(rest: str, lineno: int) -> tuple[str, str]:
    quote = rest[0]
    chars: list[str] = []
    index = 1
    while index < len(rest):
        char = rest[index]
        if char == quote:
            return "".join(chars), rest[index + 1 :]
        if char == "\\" and quote == '"' and index + 1 < len(rest):
            index += 1
            chars.append(_ESCAPES.get(rest[index], rest[index]))
        else:
            chars.append(char)
        index += 1
    raise ValueError(f"line {lineno}: unterminated {quote} quoted value")


def _split_value(rest: str, lineno: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, comment)``."""
    if rest[:1] in ("'", '"'):
        value, trailer = _parse_quoted(rest, lineno)
        trailer = trailer.strip()
        if trailer and not trailer.startswith("#"):
            raise ValueError(f"line {lineno}: unexpected text after quoted value")
        return value, trailer[1:]
    match = re.search(r"(?:^|\s)#", rest)
    if match is None:
        return rest.strip(), ""
    return rest[: match.start()].strip(), rest[match.end() :]


def parse_env_example(text: str) -> list[EnvVarSpec]:
    """Parse ``.env.example`` text into specs, in file order."""
    specs: list[EnvVarSpec] = []
    seen: set[str] = set()
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _ENTRY_RE.match(line)
        if match is None:
            raise ValueError(f"line {lineno}: expected KEY=value")
        key = match.group("key")
        if key in seen:
            raise ValueError(f"line {lineno}: duplicate key {key}")
        seen.add(key)
        value, comment = _split_value(match.group("rest"), lineno)
        type_name, required = "str", True
        annotation = _TYPE_RE.search(comment)
        if annotation is not None:
            type_name = annotation.group("type").lower()
            required = annotation.group("optional") is None
            if type_name not in VALID_TYPES:
                raise ValueError(f"line {lineno}: unknown type {type_name!r} for {key}")
        specs.append(EnvVarSpec(key, type_name, required, lineno, value))
    return specs


def load_env_example(path: Union[str, Path]) -> list[EnvVarSpec]:
    return parse_env_example(Path(path).read_text(encoding="utf-8"))


def value_matches_type(type_name: str, value: str) -> bool:
    if type_name == "int":
        return bool(_INT_RE.match(value.strip()))
    if type_name == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if type_name == "url":
        parts = urlsplit(value.strip())
        return bool(parts.scheme and parts.netloc)
    if type_name == "secret":
        return bool(value)
    return True


def check_env_contract(
    example: Union[str, Sequence[EnvVarSpec]],
    env: Mapping[str, str],
) -> EnvContractReport:
    """Validate ``env`` against ``example`` (``.env.example`` text or parsed specs)."""
    specs: Iterable[EnvVarSpec] = (
        parse_env_example(example) if isinstance(example, str) else example
    )
    documented = {spec.name: spec for spec in specs}
    diagnostics: list[EnvDiagnostic] = []
    for name, spec in documented.items():
        if name not in env:
            if spec.required:
                diagnostics.append(
                    EnvDiagnostic("missing", name, f"required {spec.type} key is not set")
                )
            continue
        value = env[name]
        if not value_matches_type(spec.type, value):
            shown = mask_value(spec, value)
            diagnostics.append(
                EnvDiagnostic("type_mismatch", name, f"expected {spec.type}, got {shown!r}")
            )
    for name in env:
        if name not in documented:
            diagnostics.append(
                EnvDiagnostic("extra", name, "key is not documented in .env.example")
            )
    diagnostics.sort(key=lambda diagnostic: (diagnostic.key, diagnostic.code))
    return EnvContractReport(tuple(diagnostics))
