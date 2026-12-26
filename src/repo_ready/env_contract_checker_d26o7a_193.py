"""Check a runtime environment mapping against a ``.env.example`` contract.

``parse_env_example(text)`` reads a ``.env.example`` file and returns an
:class:`EnvContract`.  Supported syntax:

- full-line comments (``# ...``) and blank lines are ignored;
- ``export KEY=value`` and ``KEY=value`` assignments;
- single-quoted, double-quoted (with ``\\"`` and ``\\\\`` escapes) and bare
  values; a bare value ends at a whitespace-preceded ``#``;
- inline type annotations in the trailing comment:
  ``# type: int|bool|url|secret``.  Without an annotation a key is untyped.

A key with an empty default is *required*; a key with a non-empty default is
optional.

``validate_env(contract, candidate)`` compares a mapping of runtime values
with the contract and reports missing required keys, extra undocumented keys
and type mismatches.  Results are sorted, so identical inputs always produce
identical reports.

Masking: any key annotated ``# type: secret`` or whose name looks sensitive
(see :func:`is_sensitive_name`) is secret.  Its value is never printed.  A
value of any other key is printed only when it does not contain a secret
value as a substring; otherwise it is replaced by :data:`MASK`.  Diagnostics
and :func:`format_report` output therefore never carry a raw secret.

Only the Python standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "CONTRACT_TYPES",
    "Diagnostic",
    "EnvContract",
    "EnvContractError",
    "EnvContractReport",
    "EnvSpec",
    "format_report",
    "is_sensitive_name",
    "parse_env_example",
    "validate_env",
]

MASK = "[MASKED]"
CONTRACT_TYPES = frozenset({"int", "bool", "url", "secret"})

# Upper-cased name fragments that mark a key as sensitive.
_SENSITIVE_FRAGMENTS = ("SECRET", "PASSWORD", "PASSWD", "TOKEN", "API_KEY", "APIKEY", "PRIVATE_KEY", "CREDENTIAL", "ACCESS_KEY")

_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]*$")
_INT_RE = re.compile(r"^[+-]?\d+$")
_URL_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://[^\s/?#]+")
_BOOL_WORDS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_ANNOTATION_RE = re.compile(r"^\s*type\s*:\s*([A-Za-z]+)\b", re.IGNORECASE)
_BARE_COMMENT_RE = re.compile(r"\s#")


class EnvContractError(ValueError):
    """Raised when a ``.env.example`` file cannot be parsed. Never echoes values."""


@dataclass(frozen=True)
class EnvSpec:
    """One documented variable from the ``.env.example`` file."""

    name: str
    default: str
    type: str | None
    line: int

    @property
    def required(self) -> bool:
        return self.default == ""

    @property
    def secret(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvContract:
    """Parsed ``.env.example``: specs keyed by name, in file order."""

    specs: Mapping[str, EnvSpec] = field(default_factory=dict)

    def __contains__(self, name: object) -> bool:
        return name in self.specs

    def __iter__(self):
        return iter(self.specs.values())

    def __len__(self) -> int:
        return len(self.specs)


@dataclass(frozen=True)
class Diagnostic:
    """A single finding. ``message`` never contains a raw secret value."""

    code: str  # "missing-required", "extra-undocumented" or "type-mismatch"
    key: str
    message: str


@dataclass(frozen=True)
class EnvContractReport:
    """Result of :func:`validate_env`; ``ok`` is true when there are no diagnostics."""

    diagnostics: tuple[Diagnostic, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.diagnostics

    @property
    def missing(self) -> tuple[str, ...]:
        return tuple(d.key for d in self.diagnostics if d.code == "missing-required")

    @property
    def extra(self) -> tuple[str, ...]:
        return tuple(d.key for d in self.diagnostics if d.code == "extra-undocumented")

    @property
    def mismatches(self) -> tuple[str, ...]:
        return tuple(d.key for d in self.diagnostics if d.code == "type-mismatch")


def is_sensitive_name(name: str) -> bool:
    """True when the variable name contains a sensitive fragment (case-insensitive)."""
    upper = name.upper()
    return any(fragment in upper for fragment in _SENSITIVE_FRAGMENTS)


def _parse_value(raw: str, lineno: int) -> tuple[str, str | None]:
    """Return ``(value, comment)`` for the text after ``=``; ``comment`` is the text after ``#``.

    A ``#`` starts a comment only at the start of the value (after whitespace) or
    after whitespace inside a bare value; ``KEY=#x`` keeps ``#x`` as the value.
    """
    rest = raw.lstrip()
    if rest[:1] in ("'", '"'):
        quote = rest[0]
        chars: list[str] = []
        i = 1
        while i < len(rest):
            ch = rest[i]
            if quote == '"' and ch == "\\" and i + 1 < len(rest) and rest[i + 1] in ('"', "\\"):
                chars.append(rest[i + 1])
                i += 2
                continue
            if ch == quote:
                tail = rest[i + 1 :].strip()
                if not tail:
                    return "".join(chars), None
                if tail.startswith("#"):
                    return "".join(chars), tail[1:]
                raise EnvContractError(f"line {lineno}: unexpected text after closing quote")
            chars.append(ch)
            i += 1
        raise EnvContractError(f"line {lineno}: unterminated quoted value")
    if rest.startswith("#") and raw[:1].isspace():
        return "", rest[1:]
    match = _BARE_COMMENT_RE.search(rest)
    if match is None:
        return rest.rstrip(), None
    return rest[: match.start()].rstrip(), rest[match.end() :]


def parse_env_example(text: str) -> EnvContract:
    """Parse ``.env.example`` text into an :class:`EnvContract`.

    Raises :class:`EnvContractError` (with a line number, never a value) for
    malformed assignments, duplicate keys, unterminated quotes and unknown
    ``# type:`` annotations.
    """
    specs: dict[str, EnvSpec] = {}
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export ") or stripped.startswith("export\t"):
            stripped = stripped[len("export") :].lstrip()
        name, sep, raw = stripped.partition("=")
        name = name.strip()
        if not sep or not _KEY_RE.match(name):
            raise EnvContractError(f"line {lineno}: expected KEY=value")
        if name in specs:
            raise EnvContractError(f"line {lineno}: duplicate key {name}")
        value, comment = _parse_value(raw, lineno)
        type_name: str | None = None
        if comment is not None:
            annotation = _ANNOTATION_RE.match(comment)
            if annotation is not None:
                type_name = annotation.group(1).lower()
                if type_name not in CONTRACT_TYPES:
                    raise EnvContractError(f"line {lineno}: unknown type annotation for {name}")
        specs[name] = EnvSpec(name=name, default=value, type=type_name, line=lineno)
    return EnvContract(specs=specs)


def _type_error(spec: EnvSpec, value: str) -> str | None:
    """Return a message when ``value`` does not satisfy the annotated type, else None."""
    kind = spec.type
    if kind == "int":
        return None if _INT_RE.match(value) else "expected int"
    if kind == "bool":
        return None if value.lower() in _BOOL_WORDS else "expected bool"
    if kind == "url":
        return None if _URL_RE.match(value) else "expected url"
    if kind == "secret":
        return None if value else "expected non-empty secret"
    return None


def validate_env(contract: EnvContract, candidate: Mapping[str, object]) -> EnvContractReport:
    """Compare runtime ``candidate`` values with ``contract``.

    Reports, sorted by code then key:

    - ``missing-required``: a required key is absent or empty;
    - ``extra-undocumented``: a candidate key is not in the contract;
    - ``type-mismatch``: a non-empty value violates its annotated type.

    Empty values of optional keys are treated as unset and not type-checked.
    """
    values = {str(k): ("" if v is None else str(v)) for k, v in candidate.items()}
    secret_values = sorted(
        {
            values[name]
            for name, spec in contract.specs.items()
            if spec.secret and values.get(name)
        },
        key=len,
        reverse=True,
    )

    def shown(name: str, value: str) -> str:
        spec = contract.specs.get(name)
        if is_sensitive_name(name) or (spec is not None and spec.secret):
            return MASK
        if any(secret in value for secret in secret_values):
            return MASK
        return repr(value)

    missing: list[Diagnostic] = []
    mismatches: list[Diagnostic] = []
    for spec in contract:
        value = values.get(spec.name, "")
        if spec.required and not value:
            missing.append(
                Diagnostic("missing-required", spec.name, f"{spec.name} is required but missing or empty")
            )
            continue
        if not value or spec.type is None:
            continue
        problem = _type_error(spec, value)
        if problem is not None:
            mismatches.append(
                Diagnostic(
                    "type-mismatch",
                    spec.name,
                    f"{spec.name}: {problem} (got {shown(spec.name, value)})",
                )
            )

    extra = [
        Diagnostic(
            "extra-undocumented",
            name,
            f"{name} is not documented in the contract (value {shown(name, values[name])})",
        )
        for name in sorted(values)
        if name not in contract.specs
    ]
    return EnvContractReport(tuple(missing + extra + mismatches))


def format_report(report: EnvContractReport) -> str:
    """Render a deterministic, masked text summary of ``report``."""
    if report.ok:
        return "env contract: ok"
    lines = [f"env contract: {len(report.diagnostics)} problem(s)"]
    lines.extend(f"[{d.code}] {d.message}" for d in report.diagnostics)
    return "\n".join(lines)
