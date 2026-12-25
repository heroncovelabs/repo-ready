"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into :class:`EnvSpec` entries and
:func:`check_env_contract` validates a candidate mapping against them,
returning a sorted list of :class:`EnvDiagnostic`:

- ``missing``: a required documented key is absent from the candidate;
- ``extra``: the candidate holds a key the example does not document;
- ``type_mismatch``: a value does not match the key's annotated type.

The ``.env.example`` format
---------------------------
One ``KEY=VALUE`` assignment per line, optionally prefixed with ``export``.
Blank lines and lines starting with ``#`` are ignored.  Values may be single-
or double-quoted (double quotes support ``\\"``, ``\\\\`` and ``\\n``
escapes); an unquoted value ends at a ``#`` that starts the value or follows
whitespace.  The trailing comment may carry annotations:

- ``type: int|bool|url|secret`` sets the expected type of the value;
- ``optional`` marks the key as not required.

Keys are required unless annotated ``optional``.  Malformed lines, unknown
types and duplicate keys raise :class:`ValueError` naming the line number.

Masking
-------
Diagnostics never contain a raw value of a key annotated ``type: secret`` or
whose name looks sensitive (``PASSWORD``, ``TOKEN``, ``API_KEY``...): such
values are rendered as :data:`MASK`.  ``extra`` diagnostics never include the
value at all.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from urllib.parse import urlsplit

MASK = "********"
TYPES = frozenset({"int", "bool", "url", "secret"})

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z_]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?\d+\Z")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_PARTS = frozenset(
    {
        "APIKEY",
        "AUTH",
        "CREDENTIAL",
        "CREDENTIALS",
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
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n"}
_CODE_ORDER = {"missing": 0, "extra": 1, "type_mismatch": 2}


@dataclass(frozen=True)
class EnvSpec:
    """One documented key of a ``.env.example`` file."""

    name: str
    example: str = field(repr=False)
    type: str | None
    required: bool
    line: int


@dataclass(frozen=True)
class EnvDiagnostic:
    """One contract violation; ``message`` is already masked."""

    code: str
    key: str
    message: str

    def __str__(self) -> str:
        return f"{self.code}: {self.key}: {self.message}"


def is_sensitive_name(name: str) -> bool:
    """Return whether ``name`` looks like it holds a credential."""
    return any(part in _SENSITIVE_PARTS for part in name.upper().split("_"))


def parse_env_example(text: str) -> list[EnvSpec]:
    """Parse ``.env.example`` text into specs, in file order."""
    specs: list[EnvSpec] = []
    seen: set[str] = set()
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        name, sep, rest = line.partition("=")
        name = name.strip()
        if not sep or not _KEY_RE.match(name):
            raise ValueError(f"line {lineno}: expected KEY=VALUE")
        if name in seen:
            raise ValueError(f"line {lineno}: duplicate key {name}")
        seen.add(name)
        value, comment = _split_value(rest.strip(), lineno)
        type_match = _TYPE_RE.search(comment)
        value_type = type_match.group(1).lower() if type_match else None
        if value_type is not None and value_type not in TYPES:
            raise ValueError(f"line {lineno}: unknown type {value_type!r}")
        specs.append(
            EnvSpec(
                name=name,
                example=value,
                type=value_type,
                required=not _OPTIONAL_RE.search(comment),
                line=lineno,
            )
        )
    return specs


def _split_value(rest: str, lineno: int) -> tuple[str, str]:
    """Split the text after ``=`` into the value and its trailing comment."""
    if rest[:1] in ("'", '"'):
        value, end = _read_quoted(rest, lineno)
        tail = rest[end:].strip()
        if tail and not tail.startswith("#"):
            raise ValueError(f"line {lineno}: unexpected text after quoted value")
        return value, tail[1:]
    match = re.search(r"(?:^|\s)#", rest)
    if match is None:
        return rest, ""
    return rest[: match.start()].strip(), rest[match.end() :]


def _read_quoted(rest: str, lineno: int) -> tuple[str, int]:
    """Read a quoted value; return it and the index just past the closing quote."""
    quote = rest[0]
    chars: list[str] = []
    i = 1
    while i < len(rest):
        char = rest[i]
        if char == quote:
            return "".join(chars), i + 1
        if quote == '"' and char == "\\" and i + 1 < len(rest) and rest[i + 1] in _ESCAPES:
            chars.append(_ESCAPES[rest[i + 1]])
            i += 2
            continue
        chars.append(char)
        i += 1
    raise ValueError(f"line {lineno}: unterminated quoted value")


def _matches_type(value: str, value_type: str) -> bool:
    if value_type == "int":
        return bool(_INT_RE.match(value.strip()))
    if value_type == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if value_type == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return False
        return bool(parts.scheme and parts.netloc)
    return value != ""


def _display(spec: EnvSpec, value: str) -> str:
    if spec.type == "secret" or is_sensitive_name(spec.name):
        return MASK
    return repr(value)


def check_env_contract(
    specs: Sequence[EnvSpec], env: Mapping[str, str]
) -> list[EnvDiagnostic]:
    """Validate ``env`` against ``specs``; diagnostics are sorted by key, then code."""
    diagnostics: list[EnvDiagnostic] = []
    documented = {spec.name for spec in specs}
    for spec in specs:
        if spec.name not in env:
            if spec.required:
                diagnostics.append(
                    EnvDiagnostic("missing", spec.name, "required key is not set")
                )
            continue
        value = env[spec.name]
        if spec.type is not None and not _matches_type(value, spec.type):
            diagnostics.append(
                EnvDiagnostic(
                    "type_mismatch",
                    spec.name,
                    f"expected {spec.type}, got {_display(spec, value)}",
                )
            )
    for name in env:
        if name not in documented:
            diagnostics.append(
                EnvDiagnostic("extra", name, "key is not documented in .env.example")
            )
    diagnostics.sort(key=lambda d: (d.key, _CODE_ORDER[d.code]))
    return diagnostics


def format_diagnostics(diagnostics: Sequence[EnvDiagnostic]) -> str:
    """Render diagnostics one per line; an empty contract check renders ``ok``."""
    if not diagnostics:
        return "ok"
    return "\n".join(str(diagnostic) for diagnostic in diagnostics)
