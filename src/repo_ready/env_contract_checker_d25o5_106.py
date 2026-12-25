"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic: the same inputs always produce the
same, sorted diagnostics.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Each other line is ``KEY=value``, optionally prefixed with ``export``.
- Values may be unquoted, ``'single quoted'`` (taken literally) or
  ``"double quoted"`` (supporting ``\\"``, ``\\\\`` and ``\\n`` escapes).  A
  ``#`` inside quotes is part of the value; after an unquoted value, a ``#``
  preceded by whitespace starts an inline comment.
- An inline comment may annotate the key: ``# type: int``, ``# type: bool``,
  ``# type: url`` or ``# type: secret``.  Keys without an annotation are
  ``str``.  The word ``optional`` in the inline comment marks the key as not
  required (``PORT=8080 # type: int, optional``).

Malformed lines, duplicate keys, unterminated quotes and unknown types raise
:class:`ValueError` naming the line number only, never the line content.

Validation
----------
:func:`check_env_contract` reports three kinds of :class:`EnvDiagnostic`:

- ``missing``: a required key is absent from the candidate or empty;
- ``extra``: the candidate holds a key the contract does not document (names in
  ``ignore_extra`` are skipped);
- ``type_mismatch``: a non-empty value does not parse as the declared type.

Masking
-------
A value is secret when its key is annotated ``# type: secret`` or its name
contains a sensitive word (``SECRET``, ``PASSWORD``, ``TOKEN``, ``KEY``, ...).
Secret values are replaced by :data:`MASK` in every diagnostic message, and so
is any copy of a secret embedded in a non-secret value (a password reused in a
URL, say), so raw values never reach the report.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Sequence, Union
from urllib.parse import urlsplit

ENV_TYPES = ("str", "int", "bool", "url", "secret")
MISSING = "missing"
EXTRA = "extra"
TYPE_MISMATCH = "type_mismatch"
MASK = "****"

SENSITIVE_WORDS = frozenset(
    {
        "AUTH",
        "CERT",
        "COOKIE",
        "CREDENTIAL",
        "CREDENTIALS",
        "KEY",
        "PASS",
        "PASSPHRASE",
        "PASSWD",
        "PASSWORD",
        "PRIVATE",
        "PWD",
        "SALT",
        "SECRET",
        "SESSION",
        "TOKEN",
    }
)

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z_]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?[0-9]+\Z")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_DOUBLE_QUOTE_ESCAPES = {'"': '"', "\\": "\\", "n": "\n"}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key; ``default`` is hidden from ``repr`` as it may be secret."""

    name: str
    type: str = "str"
    required: bool = True
    default: str = field(default="", repr=False)

    @property
    def secret(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True, order=True)
class EnvDiagnostic:
    key: str
    kind: str
    message: str

    def __str__(self) -> str:
        return f"{self.kind}: {self.key}: {self.message}"


@dataclass(frozen=True)
class EnvContractReport:
    diagnostics: tuple[EnvDiagnostic, ...]

    @property
    def ok(self) -> bool:
        return not self.diagnostics

    def of_kind(self, kind: str) -> tuple[EnvDiagnostic, ...]:
        return tuple(d for d in self.diagnostics if d.kind == kind)

    def format_text(self) -> str:
        if self.ok:
            return "env contract OK"
        return "\n".join(str(d) for d in self.diagnostics)

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "diagnostics": [
                {"key": d.key, "kind": d.kind, "message": d.message} for d in self.diagnostics
            ],
        }


def is_sensitive_name(name: str) -> bool:
    """Return True when any ``_``-separated word of ``name`` is sensitive."""
    words = name.upper().split("_")
    return any(word in SENSITIVE_WORDS for word in words) or "APIKEY" in words


def parse_env_example(text: str) -> tuple[EnvVarSpec, ...]:
    """Parse ``.env.example`` text into specs, in file order."""
    specs: list[EnvVarSpec] = []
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
            raise ValueError(f"line {lineno}: expected KEY=value")
        if name in seen:
            raise ValueError(f"line {lineno}: duplicate key {name}")
        seen.add(name)
        value, comment = _split_value(rest.strip(), lineno)
        specs.append(_make_spec(name, value, comment, lineno))
    return tuple(specs)


def load_env_example(path: Union[str, Path]) -> tuple[EnvVarSpec, ...]:
    return parse_env_example(Path(path).read_text(encoding="utf-8"))


def check_env_contract(
    contract: Union[str, Sequence[EnvVarSpec]],
    candidate: Mapping[str, str],
    *,
    ignore_extra: Iterable[str] = (),
) -> EnvContractReport:
    """Validate ``candidate`` against ``contract`` (specs or ``.env.example`` text)."""
    specs = parse_env_example(contract) if isinstance(contract, str) else tuple(contract)
    for key, value in candidate.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("candidate keys and values must be strings")
    documented = {spec.name: spec for spec in specs}
    ignored = set(ignore_extra)
    secret_values = sorted(
        {
            value
            for key, value in candidate.items()
            if value and (key in documented and documented[key].secret or is_sensitive_name(key))
        },
        key=lambda value: (-len(value), value),
    )
    diagnostics: list[EnvDiagnostic] = []

    for spec in specs:
        value = candidate.get(spec.name, "")
        if not value:
            if spec.required:
                diagnostics.append(
                    EnvDiagnostic(spec.name, MISSING, "required key is unset or empty")
                )
            continue
        if not _matches_type(spec.type, value):
            shown = _display(value, spec.secret, secret_values)
            diagnostics.append(
                EnvDiagnostic(spec.name, TYPE_MISMATCH, f"expected {spec.type}, got {shown}")
            )

    for key, value in candidate.items():
        if key not in documented and key not in ignored:
            shown = _display(value, is_sensitive_name(key), secret_values)
            diagnostics.append(
                EnvDiagnostic(key, EXTRA, f"undocumented key (value {shown})")
            )

    return EnvContractReport(tuple(sorted(diagnostics)))


def _split_value(rest: str, lineno: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, inline comment)``."""
    if rest[:1] in ("'", '"'):
        value, end = _read_quoted(rest, lineno)
        tail = rest[end:].strip()
        if tail and not tail.startswith("#"):
            raise ValueError(f"line {lineno}: unexpected text after quoted value")
        return value, tail[1:].strip()
    if rest.startswith("#"):
        return "", rest[1:].strip()
    match = re.search(r"\s#", rest)
    if match is None:
        return rest, ""
    return rest[: match.start()].rstrip(), rest[match.end() :].strip()


def _read_quoted(rest: str, lineno: int) -> tuple[str, int]:
    """Return the unquoted value and the index just past its closing quote."""
    quote = rest[0]
    chars: list[str] = []
    i = 1
    while i < len(rest):
        char = rest[i]
        if char == quote:
            return "".join(chars), i + 1
        if quote == '"' and char == "\\" and rest[i + 1 : i + 2] in _DOUBLE_QUOTE_ESCAPES:
            chars.append(_DOUBLE_QUOTE_ESCAPES[rest[i + 1]])
            i += 2
            continue
        chars.append(char)
        i += 1
    raise ValueError(f"line {lineno}: unterminated quoted value")


def _make_spec(name: str, value: str, comment: str, lineno: int) -> EnvVarSpec:
    type_match = _TYPE_RE.search(comment)
    env_type = type_match.group(1).lower() if type_match else "str"
    if env_type not in ENV_TYPES:
        raise ValueError(f"line {lineno}: unknown type {env_type!r} for {name}")
    required = _OPTIONAL_RE.search(comment) is None
    return EnvVarSpec(name=name, type=env_type, required=required, default=value)


def _matches_type(env_type: str, value: str) -> bool:
    if env_type == "int":
        return _INT_RE.match(value) is not None
    if env_type == "bool":
        return value.lower() in _BOOL_VALUES
    if env_type == "url":
        parts = urlsplit(value)
        return bool(parts.scheme) and bool(parts.netloc)
    return True


def _display(value: str, secret: bool, secret_values: Sequence[str]) -> str:
    """Render a value for a message, masking it or any secret embedded in it."""
    if secret:
        return MASK
    for secret_value in secret_values:
        value = value.replace(secret_value, MASK)
    return repr(value)
