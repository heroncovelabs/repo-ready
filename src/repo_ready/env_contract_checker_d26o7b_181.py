"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic: the same inputs always produce the
same, sorted diagnostics, and no raw value of a sensitive variable ever enters
a :class:`EnvDiagnostic` or the formatted report.

The ``.env.example`` format
---------------------------
One ``KEY=VALUE`` assignment per line, optionally prefixed with ``export``.
Blank lines and lines starting with ``#`` are ignored.  Values may be bare,
``"double quoted"`` (supporting ``\\"`` and ``\\\\`` escapes) or ``'single
quoted'`` (literal).  A ``#`` inside quotes is part of the value; otherwise a
comment starts at a leading ``#`` (so ``KEY= # type: secret`` documents an
empty value) or a ``#`` preceded by whitespace.  The trailing comment
may carry annotations:

- ``type: int|bool|url|secret`` sets the value type (default ``str``);
  ``secret`` accepts any string and marks the value as sensitive;
- ``secret`` after another type (``type: int secret``) keeps that type but
  also marks the value as sensitive;
- ``optional`` marks the key as not required (every other key is required).

For example::

    PORT=8080            # type: int
    DEBUG=false          # type: bool optional
    API_TOKEN="change-me" # type: secret
    PIN=0000             # type: int secret

Malformed lines (no ``=``, invalid key, unterminated quote, unknown type,
duplicate key) raise :class:`ValueError` naming the line number.

Validation
----------
:func:`check_env_contract` reports three kinds of diagnostics:

- ``missing``: a required key absent from the candidate mapping;
- ``extra``: a candidate key the contract does not document (skipped with
  ``allow_extra=True``, useful for a full ``os.environ``);
- ``type_mismatch``: a value that does not match its declared type.

Masking
-------
A value is sensitive when its key is annotated ``secret`` or its name
contains a sensitive word (``SECRET``, ``PASSWORD``, ``TOKEN``, ``KEY``, ...).
Sensitive values are rendered as ``***`` in every message, regardless of
length, so neither the value nor its size leaks.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "VALUE_TYPES",
    "EnvDiagnostic",
    "EnvVarSpec",
    "check_env_contract",
    "format_diagnostics",
    "is_sensitive",
    "mask_value",
    "parse_env_example",
]

MASK = "***"
VALUE_TYPES = ("str", "int", "bool", "url", "secret")

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_SECRET_RE = re.compile(r"\bsecret\b", re.IGNORECASE)
_SENSITIVE_WORDS = frozenset(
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
        "SECRET",
        "TOKEN",
    }
)
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_KIND_ORDER = {"missing": 0, "extra": 1, "type_mismatch": 2}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented variable from a ``.env.example`` file."""

    name: str
    type: str = "str"
    required: bool = True
    secret: bool = False
    example: str = ""
    line: int = 0


@dataclass(frozen=True)
class EnvDiagnostic:
    """One contract violation; ``message`` never contains a sensitive value."""

    kind: str
    key: str
    message: str


def is_sensitive(name: str, spec: EnvVarSpec | None = None) -> bool:
    """Return whether ``name`` (or its spec) marks the value as secret."""
    if spec is not None and (spec.secret or spec.type == "secret"):
        return True
    words = re.split(r"[^A-Za-z0-9]+|(?<=[a-z0-9])(?=[A-Z])", name)
    return any(word.upper() in _SENSITIVE_WORDS for word in words)


def mask_value(name: str, value: str, spec: EnvVarSpec | None = None) -> str:
    """Render ``value`` for diagnostics, masking it when sensitive."""
    return MASK if is_sensitive(name, spec) else repr(value)


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order."""
    specs: dict[str, EnvVarSpec] = {}
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, sep, rest = line.partition("=")
        key = key.strip()
        if not sep:
            raise ValueError(f"line {number}: expected KEY=VALUE")
        if not _KEY_RE.fullmatch(key):
            raise ValueError(f"line {number}: invalid key {key!r}")
        if key in specs:
            raise ValueError(f"line {number}: duplicate key {key!r}")
        value, comment = _split_value(rest.strip(), number)
        type_match = _TYPE_RE.search(comment)
        value_type = type_match.group(1).lower() if type_match else "str"
        if value_type not in VALUE_TYPES:
            raise ValueError(f"line {number}: unknown type {value_type!r} for {key}")
        specs[key] = EnvVarSpec(
            name=key,
            type=value_type,
            required=not _OPTIONAL_RE.search(comment),
            secret=bool(_SECRET_RE.search(comment)),
            example=value,
            line=number,
        )
    return specs


def _split_value(rest: str, number: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, trailing comment)``."""
    if rest[:1] in ("'", '"'):
        quote = rest[0]
        chars: list[str] = []
        index = 1
        while index < len(rest):
            char = rest[index]
            if quote == '"' and char == "\\" and index + 1 < len(rest):
                chars.append(rest[index + 1])
                index += 2
                continue
            if char == quote:
                tail = rest[index + 1 :].strip()
                if tail and not tail.startswith("#"):
                    raise ValueError(f"line {number}: unexpected text after quoted value")
                return "".join(chars), tail[1:]
            chars.append(char)
            index += 1
        raise ValueError(f"line {number}: unterminated quoted value")
    match = re.search(r"(?:^|\s)#", rest)
    if match is None:
        return rest, ""
    return rest[: match.start()].rstrip(), rest[match.end() :]


def _matches_type(value: str, value_type: str) -> bool:
    if value_type == "int":
        return re.fullmatch(r"[+-]?\d+", value.strip()) is not None
    if value_type == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if value_type == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return False
        return bool(re.fullmatch(r"[A-Za-z][A-Za-z0-9+.-]*", parts.scheme) and parts.netloc)
    return True


def check_env_contract(
    specs: Mapping[str, EnvVarSpec],
    env: Mapping[str, str],
    *,
    allow_extra: bool = False,
) -> list[EnvDiagnostic]:
    """Validate ``env`` against ``specs``; diagnostics sorted by kind then key."""
    diagnostics: list[EnvDiagnostic] = []
    for name, spec in specs.items():
        if name not in env:
            if spec.required:
                diagnostics.append(
                    EnvDiagnostic("missing", name, f"{name}: required key is missing")
                )
            continue
        value = env[name]
        if not _matches_type(value, spec.type):
            shown = mask_value(name, value, spec)
            diagnostics.append(
                EnvDiagnostic(
                    "type_mismatch",
                    name,
                    f"{name}: expected {spec.type}, got {shown}",
                )
            )
    if not allow_extra:
        for name in env:
            if name not in specs:
                shown = mask_value(name, env[name])
                diagnostics.append(
                    EnvDiagnostic(
                        "extra",
                        name,
                        f"{name}: undocumented key (value {shown})",
                    )
                )
    return sorted(diagnostics, key=lambda d: (_KIND_ORDER[d.kind], d.key))


def format_diagnostics(diagnostics: list[EnvDiagnostic]) -> str:
    """Render diagnostics as one ``[kind] message`` line each."""
    if not diagnostics:
        return "env contract OK"
    return "\n".join(f"[{d.kind}] {d.message}" for d in diagnostics)
