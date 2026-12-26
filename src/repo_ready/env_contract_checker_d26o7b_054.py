"""Check a runtime environment mapping against a ``.env.example`` contract.

``parse_env_example(text)`` reads a ``.env.example`` file into
``EnvVarSpec`` records. Supported syntax:

- full-line comments (``# ...``) and blank lines;
- ``KEY=value``, ``export KEY=value``, and single- or double-quoted values
  (``#`` inside quotes is literal);
- inline comments after unquoted values (``KEY=x # note``);
- inline type annotations in the comment: ``# type: int|bool|url|secret``.

A key with an empty value and no default is *required*; a key with a value
is optional. Keys annotated ``secret`` or whose name looks sensitive
(``PASSWORD``, ``API_KEY``, ``TOKEN``, ...) are secret.

``check_env_contract(example_text, candidate)`` compares a candidate mapping
(e.g. ``os.environ``) with the contract and reports:

- ``missing``: a required key is absent or empty;
- ``undocumented``: a candidate key is not in the example;
- ``type_mismatch``: a non-empty value does not satisfy its annotated type
  (``secret`` values must not be blank).

Diagnostics never contain raw values of secret or sensitive keys; those are
replaced by ``MASK``. Output is deterministic (sorted by key, then kind).
Only the Python standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "ENV_TYPES",
    "ContractFinding",
    "ContractReport",
    "EnvExampleError",
    "EnvVarSpec",
    "check_env_contract",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
]

MASK = "********"
ENV_TYPES = ("int", "bool", "url", "secret")

FindingKind = Literal["missing", "undocumented", "type_mismatch"]
_KIND_ORDER: dict[str, int] = {"missing": 0, "type_mismatch": 1, "undocumented": 2}

# Fragments of a compacted (lower-cased, alphanumeric-only) key name that mark it as sensitive.
_SENSITIVE_NAME_FRAGMENTS = (
    "accesskey",
    "apikey",
    "auth",
    "credential",
    "passwd",
    "password",
    "privatekey",
    "secret",
    "token",
)

_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]*$")
_TYPE_ANNOTATION_RE = re.compile(r"#\s*type\s*:\s*([A-Za-z_]+)", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?\d+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})


class EnvExampleError(ValueError):
    """Raised when a ``.env.example`` file cannot be parsed."""


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented variable from a ``.env.example`` file."""

    key: str
    line: int
    required: bool
    type: str | None
    secret: bool


@dataclass(frozen=True)
class ContractFinding:
    """A single contract violation. ``detail`` never contains a raw sensitive value."""

    kind: FindingKind
    key: str
    detail: str


@dataclass(frozen=True)
class ContractReport:
    """Result of ``check_env_contract``; findings are sorted by key, then kind."""

    findings: tuple[ContractFinding, ...]

    @property
    def ok(self) -> bool:
        return not self.findings

    def render(self) -> str:
        if self.ok:
            return "env contract: ok"
        lines = [f"env contract: {len(self.findings)} problem(s)"]
        lines.extend(f"{f.kind}: {f.key}: {f.detail}" for f in self.findings)
        return "\n".join(lines)


def is_sensitive_name(key: str) -> bool:
    """Return True when a variable name looks like it holds a credential."""
    compact = re.sub(r"[^a-z0-9]", "", key.lower())
    return any(fragment in compact for fragment in _SENSITIVE_NAME_FRAGMENTS)


def mask_value(value: str) -> str:
    """Return the fixed mask in place of a sensitive value."""
    return MASK


def _parse_value(raw: str, line_no: int) -> tuple[str, str]:
    """Split the right-hand side of ``KEY=`` into (value, inline comment)."""
    stripped = raw.strip()
    if stripped[:1] in ("'", '"'):
        quote = stripped[0]
        end = stripped.find(quote, 1)
        if end == -1:
            raise EnvExampleError(f"line {line_no}: unterminated quoted value")
        value = stripped[1:end]
        rest = stripped[end + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise EnvExampleError(f"line {line_no}: unexpected text after quoted value")
        return value, rest
    if stripped.startswith("#"):
        return "", stripped
    value, sep, comment = stripped.partition(" #")
    if not sep:
        value, sep, comment = stripped.partition("\t#")
    if not sep:
        return stripped, ""
    return value.strip(), "#" + comment


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by variable name, in file order."""
    specs: dict[str, EnvVarSpec] = {}
    for line_no, line in enumerate(text.splitlines(), start=1):
        body = line.strip()
        if not body or body.startswith("#"):
            continue
        if body.startswith("export "):
            body = body[len("export ") :].lstrip()
        key, sep, raw = body.partition("=")
        key = key.strip()
        if not sep or not _KEY_RE.match(key):
            raise EnvExampleError(f"line {line_no}: expected KEY=value, got {line.strip()!r}")
        if key in specs:
            raise EnvExampleError(f"line {line_no}: duplicate key {key!r}")
        value, comment = _parse_value(raw, line_no)

        type_name: str | None = None
        match = _TYPE_ANNOTATION_RE.search(comment)
        if match:
            annotated = match.group(1).lower()
            if annotated not in ENV_TYPES:
                raise EnvExampleError(
                    f"line {line_no}: unknown type {match.group(1)!r} for {key}; expected one of {', '.join(ENV_TYPES)}"
                )
            type_name = annotated

        secret = type_name == "secret" or is_sensitive_name(key)
        specs[key] = EnvVarSpec(
            key=key,
            line=line_no,
            required=value == "",
            type=type_name,
            secret=secret,
        )
    return specs


def _satisfies(type_name: str, value: str) -> bool:
    if type_name == "int":
        return _INT_RE.fullmatch(value) is not None
    if type_name == "bool":
        return value.lower() in _BOOL_VALUES
    if type_name == "url":
        try:
            parts = urlsplit(value)
        except ValueError:
            return False
        return bool(parts.scheme) and bool(parts.netloc)
    if type_name == "secret":
        return value.strip() != ""
    return True


def _display(spec: EnvVarSpec, value: str) -> str:
    return mask_value(value) if spec.secret else repr(value)


def check_env_contract(example_text: str, candidate: Mapping[str, str]) -> ContractReport:
    """Compare ``candidate`` with the contract in ``example_text``."""
    specs = parse_env_example(example_text)
    findings: list[ContractFinding] = []

    for key, spec in specs.items():
        value = candidate.get(key, "")
        if spec.required and value == "":
            findings.append(ContractFinding("missing", key, "required variable is not set"))
            continue
        if value == "" or spec.type is None:
            continue
        if not _satisfies(spec.type, value):
            findings.append(
                ContractFinding(
                    "type_mismatch",
                    key,
                    f"expected {spec.type}, got {_display(spec, value)}",
                )
            )

    for key in candidate:
        if key not in specs:
            findings.append(ContractFinding("undocumented", key, "not documented in .env.example"))

    findings.sort(key=lambda f: (f.key, _KIND_ORDER[f.kind]))
    return ContractReport(tuple(findings))
