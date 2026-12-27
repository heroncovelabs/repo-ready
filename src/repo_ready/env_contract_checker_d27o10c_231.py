"""Check a candidate runtime environment against an ``.env.example`` contract.

``parse_env_example(text)`` reads a template file and returns one ``EnvSpec``
per key. Supported syntax:

- blank lines and full-line ``#`` comments are ignored;
- an optional ``export `` prefix, ``KEY=value`` assignments;
- single- or double-quoted values (``#`` inside quotes is literal);
- unquoted values may end with an inline comment (`` # ...``);
- an inline type annotation in that comment: ``# type: int|bool|url|secret``.
  Keys without an annotation are plain strings.

A key is *required* when its template value is empty. A key whose template
value is non-empty is optional and that value is its default.

``validate_candidate(spec, candidate)`` compares a mapping of runtime values
with the contract and reports missing required keys, extra undocumented keys
and type mismatches. ``check_env_contract(example_text, candidate)`` does both.

Secret-annotated keys and keys whose names look sensitive (``PASSWORD``,
``API_KEY``, ``TOKEN``, ...) are masked: their values are never rendered in a
report, nor in ``repr`` of a spec. Only the Python standard library is used and
results are fully deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "ContractReport",
    "EnvContractError",
    "EnvSpec",
    "TypeMismatch",
    "check_env_contract",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
    "validate_candidate",
]

MASK = "********"

VALID_TYPES = frozenset({"str", "int", "bool", "url", "secret"})

# Fragments of a compacted (lower-cased, alphanumeric-only) key name that mark it as sensitive.
_SENSITIVE_FRAGMENTS = (
    "accesskey",
    "apikey",
    "auth",
    "credential",
    "passwd",
    "password",
    "privatekey",
    "secret",
    "session",
    "token",
)

_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]*$")
_INT_RE = re.compile(r"^[+-]?\d+$")
_TYPE_ANNOTATION_RE = re.compile(r"#\s*type:\s*([A-Za-z]+)\s*$", re.IGNORECASE)
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})


class EnvContractError(ValueError):
    """Raised when an ``.env.example`` file is malformed."""


@dataclass(frozen=True)
class EnvSpec:
    """One documented key from an ``.env.example`` file."""

    name: str
    type: str = "str"
    required: bool = False
    default: str = field(default="", repr=False)
    line: int = 0

    @property
    def secret(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class TypeMismatch:
    """A candidate value that does not satisfy its documented type."""

    name: str
    expected: str
    value: str = field(repr=False)
    secret: bool

    def describe(self) -> str:
        return f"{self.name}: expected {self.expected}, got {mask_value(self.value, self.secret)}"


@dataclass(frozen=True)
class ContractReport:
    """Outcome of comparing a candidate environment with a contract."""

    missing: tuple[str, ...] = ()
    extra: tuple[str, ...] = ()
    type_errors: tuple[TypeMismatch, ...] = ()

    @property
    def ok(self) -> bool:
        return not (self.missing or self.extra or self.type_errors)

    def render(self) -> list[str]:
        """Human-readable diagnostics. Secret values are masked."""
        lines = [f"missing required key: {name}" for name in self.missing]
        lines += [f"extra undocumented key: {name}" for name in self.extra]
        lines += [f"type error: {err.describe()}" for err in self.type_errors]
        return lines


def is_sensitive_name(name: str) -> bool:
    """Return True when a key name looks like it holds a credential."""
    compact = re.sub(r"[^a-z0-9]", "", name.lower())
    return any(fragment in compact for fragment in _SENSITIVE_FRAGMENTS)


def mask_value(value: str, secret: bool = True) -> str:
    """Return ``MASK`` for secret values, otherwise a quoted repr of the value."""
    return MASK if secret else repr(value)


def _split_value(raw: str, lineno: int) -> tuple[str, str]:
    """Split the text after ``=`` into (value, trailing comment)."""
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        quote = raw[0]
        end = raw.find(quote, 1)
        if end == -1:
            raise EnvContractError(f"line {lineno}: unterminated quoted value")
        rest = raw[end + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise EnvContractError(f"line {lineno}: unexpected text after quoted value")
        return raw[1:end], rest
    match = re.search(r"(^|\s)#", raw)
    if match:
        return raw[: match.start()].strip(), raw[match.start() :].strip()
    return raw, ""


def parse_env_example(text: str) -> dict[str, EnvSpec]:
    """Parse ``.env.example`` text into a mapping of key name to ``EnvSpec``."""
    specs: dict[str, EnvSpec] = {}
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[len("export ") :].lstrip()
        if "=" not in stripped:
            raise EnvContractError(f"line {lineno}: expected KEY=value")
        name, _, raw = stripped.partition("=")
        name = name.strip()
        if not _KEY_RE.match(name):
            raise EnvContractError(f"line {lineno}: invalid key name {name!r}")
        if name in specs:
            raise EnvContractError(f"line {lineno}: duplicate key {name}")
        value, comment = _split_value(raw, lineno)
        type_name = "str"
        annotation = _TYPE_ANNOTATION_RE.search(comment)
        if annotation:
            type_name = annotation.group(1).lower()
            if type_name not in VALID_TYPES:
                raise EnvContractError(f"line {lineno}: unknown type annotation {annotation.group(1)!r}")
        specs[name] = EnvSpec(
            name=name,
            type=type_name,
            required=value == "",
            default=value,
            line=lineno,
        )
    return specs


def _type_ok(type_name: str, value: str) -> bool:
    if type_name == "int":
        return _INT_RE.match(value.strip()) is not None
    if type_name == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if type_name == "url":
        parts = urlsplit(value.strip())
        return bool(parts.scheme) and bool(parts.netloc)
    return True  # str and secret accept any text


def validate_candidate(spec: Mapping[str, EnvSpec], candidate: Mapping[str, str]) -> ContractReport:
    """Compare candidate runtime values with a parsed contract."""
    missing: list[str] = []
    type_errors: list[TypeMismatch] = []
    for name in sorted(spec):
        item = spec[name]
        value = candidate.get(name)
        if value is None or value.strip() == "":
            if item.required:
                missing.append(name)
            continue
        if not _type_ok(item.type, value):
            type_errors.append(TypeMismatch(name=name, expected=item.type, value=value, secret=item.secret))
    extra = sorted(name for name in candidate if name not in spec)
    return ContractReport(missing=tuple(missing), extra=tuple(extra), type_errors=tuple(type_errors))


def check_env_contract(example_text: str, candidate: Mapping[str, str]) -> ContractReport:
    """Parse ``example_text`` and validate ``candidate`` against it."""
    return validate_candidate(parse_env_example(example_text), candidate)
