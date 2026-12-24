"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` reads the
text of a ``.env.example`` file into an ordered mapping of :class:`EnvVarSpec`,
and :func:`check_env_contract` compares a candidate mapping (for example
``os.environ``) with it, returning a :class:`ContractReport` whose diagnostics
are sorted by key and code.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Each other line is ``KEY=VALUE``, optionally prefixed with ``export``.
- ``VALUE`` may be unquoted (ending at whitespace followed by ``#``), single
  quoted (taken literally) or double quoted (``\\"``, ``\\\\`` and ``\\n``
  escapes are decoded).
- An inline comment may carry a type annotation, ``# type: int``, where the
  type is one of ``str`` (the default), ``int``, ``bool``, ``url`` or
  ``secret``.  The word ``optional`` in the inline comment marks the key as not
  required, e.g. ``# type: int, optional``.

Malformed lines and unknown types raise :class:`ValueError` naming the line.

Diagnostics
-----------
- ``missing``: a required key is absent from the candidate;
- ``extra``: the candidate holds a key the contract does not document (only
  reported when ``allow_extra`` is false);
- ``type_mismatch``: a value does not match its annotated type.

Values of keys annotated ``secret`` or with a sensitive-looking name (see
:func:`is_sensitive_name`) are replaced by :data:`MASK` in every diagnostic, so
raw secret values never appear in messages or reprs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Mapping
from urllib.parse import urlsplit

MASK = "******"

SUPPORTED_TYPES = ("str", "int", "bool", "url", "secret")

_LINE_RE = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z_]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_INT_RE = re.compile(r"^[+-]?\d+$")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_DOUBLE_QUOTE_ESCAPES = {'"': '"', "\\": "\\", "n": "\n"}

_SENSITIVE_SUBSTRINGS = (
    "SECRET",
    "PASSWORD",
    "PASSWD",
    "TOKEN",
    "CREDENTIAL",
    "PRIVATE",
    "APIKEY",
)
_SENSITIVE_TOKENS = frozenset({"KEY", "PWD", "AUTH", "SALT"})


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented variable from a ``.env.example`` file."""

    name: str
    type: str = "str"
    required: bool = True
    default: str = field(default="", repr=False)
    line: int = 0

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class Diagnostic:
    """One contract violation; ``message`` never holds a sensitive value."""

    code: str
    key: str
    message: str


@dataclass(frozen=True)
class ContractReport:
    diagnostics: tuple[Diagnostic, ...]

    @property
    def ok(self) -> bool:
        return not self.diagnostics

    def format(self) -> str:
        return "\n".join(f"{d.code}: {d.message}" for d in self.diagnostics)


def is_sensitive_name(name: str) -> bool:
    """Return whether ``name`` looks like it holds a secret value."""
    upper = name.upper()
    if any(part in upper for part in _SENSITIVE_SUBSTRINGS):
        return True
    return any(token in _SENSITIVE_TOKENS for token in upper.split("_"))


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order."""
    specs: dict[str, EnvVarSpec] = {}
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _LINE_RE.match(line)
        if match is None:
            raise ValueError(f"line {lineno}: expected KEY=VALUE")
        name, rest = match.groups()
        value, comment = _split_value(rest, lineno)
        type_match = _TYPE_RE.search(comment)
        var_type = type_match.group(1).lower() if type_match else "str"
        if var_type not in SUPPORTED_TYPES:
            raise ValueError(f"line {lineno}: unknown type {var_type!r} for {name}")
        if name in specs:
            raise ValueError(f"line {lineno}: duplicate key {name}")
        specs[name] = EnvVarSpec(
            name=name,
            type=var_type,
            required=_OPTIONAL_RE.search(comment) is None,
            default=value,
            line=lineno,
        )
    return specs


def _split_value(rest: str, lineno: int) -> tuple[str, str]:
    """Split the text after ``=`` into the value and its inline comment."""
    if rest[:1] in ("'", '"'):
        quote = rest[0]
        chars: list[str] = []
        index = 1
        while index < len(rest) and rest[index] != quote:
            char = rest[index]
            if quote == '"' and char == "\\" and index + 1 < len(rest):
                escaped = rest[index + 1]
                char = _DOUBLE_QUOTE_ESCAPES.get(escaped, "\\" + escaped)
                index += 1
            chars.append(char)
            index += 1
        if index >= len(rest):
            raise ValueError(f"line {lineno}: unterminated quoted value")
        remainder = rest[index + 1 :].strip()
        if remainder and not remainder.startswith("#"):
            raise ValueError(f"line {lineno}: unexpected text after quoted value")
        return "".join(chars), remainder[1:]
    if rest.startswith("#"):
        return "", rest[1:]
    match = re.search(r"\s#", rest)
    if match is None:
        return rest.strip(), ""
    return rest[: match.start()].strip(), rest[match.end() :]


def _matches_type(value: str, var_type: str) -> bool:
    if var_type == "int":
        return _INT_RE.match(value.strip()) is not None
    if var_type == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if var_type == "url":
        parts = urlsplit(value.strip())
        return bool(parts.scheme and parts.netloc)
    if var_type == "secret":
        return bool(value)
    return True


def check_env_contract(
    contract: Mapping[str, EnvVarSpec] | str,
    candidate: Mapping[str, str],
    *,
    allow_extra: bool = False,
) -> ContractReport:
    """Validate ``candidate`` against ``contract`` (specs or ``.env.example`` text)."""
    specs = parse_env_example(contract) if isinstance(contract, str) else contract
    diagnostics: list[Diagnostic] = []
    for name, spec in specs.items():
        if name not in candidate:
            if spec.required:
                diagnostics.append(
                    Diagnostic("missing", name, f"{name} is required but not set")
                )
            continue
        value = candidate[name]
        if not _matches_type(value, spec.type):
            shown = MASK if spec.sensitive else repr(value)
            diagnostics.append(
                Diagnostic(
                    "type_mismatch",
                    name,
                    f"{name} expected {spec.type}, got {shown}",
                )
            )
    if not allow_extra:
        for name in candidate:
            if name not in specs:
                diagnostics.append(
                    Diagnostic("extra", name, f"{name} is not documented in .env.example")
                )
    diagnostics.sort(key=lambda d: (d.key, d.code))
    return ContractReport(tuple(diagnostics))
