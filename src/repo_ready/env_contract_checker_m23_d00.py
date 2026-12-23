"""Check a runtime environment mapping against a ``.env.example`` contract.

``parse_env_example`` reads ``KEY=value`` lines (optional ``export`` prefix,
single or double quoted values, ``#`` comments) and returns an ``EnvContract``.
An inline ``# type: int|bool|url|secret`` annotation on a line declares the
expected type of that key. A key with an empty documented value is required.

``check_contract`` compares a candidate mapping with the contract and reports
missing required keys, extra undocumented keys and type mismatches.

Secret values are never echoed: a key is secret when it is annotated
``# type: secret`` or when one of its ``_``-separated name parts is sensitive
(``SECRET``, ``TOKEN``, ``PASSWORD``, ...). Diagnostics show ``***`` in place of
such values. Only the Python standard library is used; results are deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "ALLOWED_TYPES",
    "SECRET_NAME_PARTS",
    "MASK",
    "EnvContractError",
    "EnvSpec",
    "EnvContract",
    "TypeMismatch",
    "ContractReport",
    "parse_env_example",
    "check_contract",
    "mask_value",
    "render_report",
]

ALLOWED_TYPES: frozenset[str] = frozenset({"int", "bool", "url", "secret"})
SECRET_NAME_PARTS: frozenset[str] = frozenset(
    {"APIKEY", "CREDENTIAL", "CREDENTIALS", "KEY", "PASSWD", "PASSWORD", "PRIVATE", "PWD", "SECRET", "TOKEN"}
)
MASK = "***"

_ASSIGNMENT = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$")
_TYPE_NOTE = re.compile(r"#\s*type:\s*([A-Za-z]+)\b", re.IGNORECASE)
_INLINE_COMMENT = re.compile(r"(?:^|\s)#")
_INT = re.compile(r"^[+-]?\d+$")
_URL = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*://[^\s/]+\S*$")
_BOOL_WORDS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})


class EnvContractError(ValueError):
    """Raised for a malformed ``.env.example`` file. Messages never contain values."""


@dataclass(frozen=True)
class EnvSpec:
    """One documented key: its default value, expected type and flags."""

    name: str
    default: str
    type: str | None
    required: bool
    secret: bool


@dataclass(frozen=True)
class EnvContract:
    """Documented keys of a ``.env.example`` file, keyed by name."""

    specs: Mapping[str, EnvSpec] = field(default_factory=dict)


@dataclass(frozen=True)
class TypeMismatch:
    key: str
    expected: str
    got: str  # masked when the key is secret


@dataclass(frozen=True)
class ContractReport:
    missing: tuple[str, ...] = ()
    extra: tuple[str, ...] = ()
    mismatches: tuple[TypeMismatch, ...] = ()

    @property
    def ok(self) -> bool:
        return not (self.missing or self.extra or self.mismatches)


def _is_sensitive_name(name: str) -> bool:
    return any(part in SECRET_NAME_PARTS for part in name.upper().split("_"))


def _split_value(name: str, rest: str) -> tuple[str, str]:
    """Return ``(value, trailing_comment)`` for the text after ``=``."""
    if rest[:1] in ("'", '"'):
        quote = rest[0]
        end = rest.find(quote, 1)
        if end == -1:
            raise EnvContractError(f"unterminated quoted value for {name}")
        trailing = rest[end + 1 :].strip()
        if trailing and not trailing.startswith("#"):
            raise EnvContractError(f"unexpected text after quoted value for {name}")
        return rest[1:end], trailing
    match = _INLINE_COMMENT.search(rest)
    if match is None:
        return rest.strip(), ""
    return rest[: match.start()].strip(), rest[match.start() :].strip()


def parse_env_example(text: str) -> EnvContract:
    """Parse ``.env.example`` text into an :class:`EnvContract`.

    Raises :class:`EnvContractError` for an unknown ``# type:`` annotation,
    a malformed quoted value or a key that is declared twice.
    """
    specs: dict[str, EnvSpec] = {}
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _ASSIGNMENT.match(line)
        if match is None:
            continue
        name, rest = match.group(1), match.group(2)
        try:
            value, trailing = _split_value(name, rest)
        except EnvContractError as exc:
            raise EnvContractError(f"line {line_no}: {exc}") from None
        note = _TYPE_NOTE.search(trailing)
        declared = note.group(1).lower() if note else None
        if declared is not None and declared not in ALLOWED_TYPES:
            raise EnvContractError(f"line {line_no}: unknown type '{declared}' for {name}")
        if name in specs:
            raise EnvContractError(f"line {line_no}: duplicate key {name}")
        specs[name] = EnvSpec(
            name=name,
            default=value,
            type=declared,
            required=value == "",
            secret=declared == "secret" or _is_sensitive_name(name),
        )
    return EnvContract(specs=specs)


def _type_ok(expected: str, value: str) -> bool:
    if expected == "int":
        return _INT.match(value) is not None
    if expected == "bool":
        return value.lower() in _BOOL_WORDS
    if expected == "url":
        return _URL.match(value) is not None
    return True  # secret: any value is acceptable


def mask_value(spec: EnvSpec, value: str) -> str:
    """Return ``value`` unless the key is secret, in which case return :data:`MASK`."""
    return MASK if spec.secret else value


def check_contract(contract: EnvContract, candidate: Mapping[str, Any]) -> ContractReport:
    """Compare ``candidate`` with ``contract``.

    A required key is missing when it is absent, ``None`` or empty. Optional
    keys that are empty or absent are not type-checked.
    """
    values: dict[str, str] = {}
    for key, raw in candidate.items():
        if raw is not None:
            values[key] = str(raw)

    missing = []
    mismatches = []
    for name in sorted(contract.specs):
        spec = contract.specs[name]
        value = values.get(name, "")
        if value == "":
            if spec.required:
                missing.append(name)
            continue
        expected = spec.type
        if expected is not None and not _type_ok(expected, value):
            mismatches.append(TypeMismatch(key=name, expected=expected, got=mask_value(spec, value)))

    extra = sorted(name for name in values if name not in contract.specs)
    return ContractReport(
        missing=tuple(missing),
        extra=tuple(extra),
        mismatches=tuple(mismatches),
    )


def render_report(report: ContractReport) -> str:
    """Render a human-readable report. Secret values never appear in it."""
    if report.ok:
        return "env contract: ok"
    lines = ["env contract: failed"]
    if report.missing:
        lines.append("missing required: " + ", ".join(report.missing))
    if report.extra:
        lines.append("extra undocumented: " + ", ".join(report.extra))
    for item in report.mismatches:
        lines.append(f"type mismatch: {item.key} expected {item.expected}, got {item.got}")
    return "\n".join(lines)
