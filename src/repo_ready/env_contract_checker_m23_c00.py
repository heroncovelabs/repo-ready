"""Check a runtime environment mapping against a ``.env.example`` contract.

``parse_env_example`` reads ``KEY=value`` lines (optional ``export`` prefix,
single or double quoted values, ``#`` comments). An inline annotation
``# type: int|bool|url|secret`` on an assignment declares the expected type.
A key whose example value is empty is required; a key with a value is optional.

``validate_env`` compares a candidate mapping with the parsed contract and
reports missing required keys, extra undocumented keys and type mismatches.

Values of secret-annotated keys and of sensitive-named keys (``SECRET``,
``TOKEN``, ``PASSWORD``, ``KEY``, ...) are never shown: every diagnostic
prints ``MASK`` in their place. Only the Python standard library is used and
results are fully deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

from repo_ready.env_example_audit import SECRET_NAME_PARTS

__all__ = [
    "MASK",
    "TYPES",
    "EnvContractError",
    "EnvReport",
    "EnvVar",
    "TypeMismatch",
    "check_env_contract",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
    "validate_env",
]

MASK = "****"
TYPES: tuple[str, ...] = ("int", "bool", "url", "secret")

_ASSIGNMENT = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$")
_TYPE_ANNOTATION = re.compile(r"#\s*type:\s*([A-Za-z]+)", re.IGNORECASE)
_UNQUOTED_COMMENT = re.compile(r"(^|\s)#")
_INT = re.compile(r"[+-]?\d+")
_BOOL_WORDS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})


class EnvContractError(ValueError):
    """Raised for malformed ``.env.example`` content."""


@dataclass(frozen=True)
class EnvVar:
    """One documented key from a ``.env.example`` file."""

    name: str
    default: str
    type: str | None  # one of TYPES, or None for an untyped string
    required: bool

    @property
    def masked(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class TypeMismatch:
    """A candidate value that does not satisfy its declared type."""

    key: str
    expected: str
    shown: str  # the value, or MASK for secret or sensitive keys

    def __str__(self) -> str:
        return f"type mismatch for {self.key}: expected {self.expected}, got {self.shown}"


@dataclass(frozen=True)
class EnvReport:
    """Result of validating a candidate mapping against a contract."""

    missing: tuple[str, ...]
    extra: tuple[str, ...]
    type_errors: tuple[TypeMismatch, ...]

    @property
    def ok(self) -> bool:
        return not (self.missing or self.extra or self.type_errors)

    def diagnostics(self) -> list[str]:
        lines = [f"missing required key: {key}" for key in self.missing]
        lines += [f"extra undocumented key: {key}" for key in self.extra]
        lines += [str(mismatch) for mismatch in self.type_errors]
        return lines


def is_sensitive_name(name: str) -> bool:
    """Return True when one ``_``-separated part of ``name`` is a secret word."""
    return any(part in SECRET_NAME_PARTS for part in name.upper().split("_"))


def mask_value(spec: EnvVar, value: str) -> str:
    """Return the value for diagnostics, or ``MASK`` when the key is sensitive."""
    return MASK if spec.masked else repr(value)


def _split_value(lineno: int, raw: str) -> tuple[str, str]:
    """Split the text after ``=`` into (value, trailing comment/annotation text)."""
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        end = raw.find(raw[0], 1)
        if end == -1:
            raise EnvContractError(f"line {lineno}: unterminated quoted value")
        return raw[1:end], raw[end + 1 :]
    match = _UNQUOTED_COMMENT.search(raw)
    if match is None:
        return raw, ""
    return raw[: match.start()].rstrip(), raw[match.start() :]


def parse_env_example(text: str) -> dict[str, EnvVar]:
    """Parse ``.env.example`` text into a mapping of key name to ``EnvVar``.

    A repeated key keeps its last definition. Lines that are not assignments
    are ignored. Raises ``EnvContractError`` for an unterminated quoted value
    or an unknown ``# type:`` annotation.
    """
    specs: dict[str, EnvVar] = {}
    for lineno, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _ASSIGNMENT.match(stripped)
        if match is None:
            continue
        name, default, trailer = match.group(1), *_split_value(lineno, match.group(2))
        kind = None
        annotation = _TYPE_ANNOTATION.search(trailer)
        if annotation is not None:
            kind = annotation.group(1).lower()
            if kind not in TYPES:
                raise EnvContractError(f"line {lineno}: unknown type annotation {kind!r}")
        specs[name] = EnvVar(name=name, default=default, type=kind, required=default == "")
    return specs


def _matches_type(kind: str | None, text: str) -> bool:
    if kind is None or kind == "secret":
        return True
    if kind == "int":
        return _INT.fullmatch(text) is not None
    if kind == "bool":
        return text.lower() in _BOOL_WORDS
    # kind == "url"
    parts = urlsplit(text)
    return bool(parts.scheme and parts.netloc)


def validate_env(specs: Mapping[str, EnvVar], candidate: Mapping[str, object]) -> EnvReport:
    """Compare ``candidate`` with the contract ``specs``.

    A key is missing when it is required and absent, ``None`` or empty. Extra
    keys are candidate keys with no documented entry. Empty optional values are
    not type-checked. Diagnostics never reveal secret or sensitive values.
    """
    missing: list[str] = []
    type_errors: list[TypeMismatch] = []
    for name, spec in specs.items():
        value = candidate.get(name)
        if value is None or value == "":
            if spec.required:
                missing.append(name)
            continue
        text = str(value)
        if not _matches_type(spec.type, text):
            type_errors.append(TypeMismatch(name, spec.type or "str", mask_value(spec, text)))
    extra = sorted(key for key in candidate if key not in specs)
    return EnvReport(tuple(missing), tuple(extra), tuple(type_errors))


def check_env_contract(example_text: str, candidate: Mapping[str, object]) -> EnvReport:
    """Parse ``example_text`` and validate ``candidate`` against it."""
    return validate_env(parse_env_example(example_text), candidate)
