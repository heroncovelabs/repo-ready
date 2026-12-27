"""Check a runtime environment mapping against a ``.env.example`` contract.

``parse_env_example(text)`` reads a ``.env.example`` file and returns an
:class:`EnvContract`. Supported syntax:

- blank lines and full-line comments (``# ...``);
- an optional ``export `` prefix, ``KEY=value`` assignments;
- single- or double-quoted values (quotes are removed, ``#`` inside quotes is
  literal);
- trailing inline comments on unquoted or quoted values;
- inline type annotations written as a trailing comment:
  ``PORT=8080  # type: int``. Allowed types are ``int``, ``bool``, ``url`` and
  ``secret``; a key without an annotation is a plain string.

A key whose example value is empty is *required*; a key with an example value
is optional and the value is only a documented default (it is never reported).

``validate_env_contract(contract, candidate)`` compares a candidate mapping
(for example ``os.environ``) with the contract and returns an
:class:`EnvContractReport` listing, in sorted order:

- ``missing``: required keys that are absent or empty in the candidate;
- ``extra``: candidate keys the contract does not document;
- ``type_errors``: present, non-empty values that do not match their type.

Masking: keys annotated ``# type: secret`` and keys whose names look sensitive
(``PASSWORD``, ``SECRET``, ``TOKEN``, ``API_KEY``, ``PRIVATE_KEY``, ...) are
*sensitive*. Their values never appear in any diagnostic; they are rendered as
``MASK``. Values of extra keys and of type-mismatched keys are never rendered:
type errors name the key and the expected type, and say the value is withheld.
A value can look like a secret under any name, so no value is echoed.

Only the standard library is used; results are deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "EnvContract",
    "EnvContractError",
    "EnvContractReport",
    "EnvVariable",
    "TypeMismatch",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
    "validate_env_contract",
]

MASK = "***"

TYPES = ("str", "int", "bool", "url", "secret")

# Fragments of a compacted (upper-case, alphanumeric-only) key name that mark it sensitive.
_SENSITIVE_FRAGMENTS = ("ACCESSKEY", "APIKEY", "CREDENTIAL", "PASSWD", "PASSWORD", "PRIVATEKEY", "SECRET", "TOKEN")

_KEY = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_ANNOTATION = re.compile(r"(?:^|\s)type\s*:\s*([A-Za-z_]+)\b", re.IGNORECASE)
_INLINE_COMMENT = re.compile(r"\s#")
_INT = re.compile(r"^[+-]?\d+$")
_BOOL_TRUE = frozenset({"1", "true", "yes", "on"})
_BOOL_FALSE = frozenset({"0", "false", "no", "off"})


class EnvContractError(ValueError):
    """Raised for malformed ``.env.example`` content. Messages carry line numbers, never values."""


@dataclass(frozen=True)
class EnvVariable:
    """One documented key. ``has_default`` is True when the example gives a value."""

    name: str
    type: str
    required: bool
    sensitive: bool
    has_default: bool
    line: int


@dataclass(frozen=True)
class EnvContract:
    """Documented keys keyed by name, in file order."""

    variables: Mapping[str, EnvVariable]


@dataclass(frozen=True)
class TypeMismatch:
    """A present value that does not satisfy its declared type. The value itself is withheld."""

    name: str
    expected: str
    message: str


@dataclass(frozen=True)
class EnvContractReport:
    missing: tuple[str, ...] = ()
    extra: tuple[str, ...] = ()
    type_errors: tuple[TypeMismatch, ...] = ()

    @property
    def ok(self) -> bool:
        return not (self.missing or self.extra or self.type_errors)

    def render(self) -> str:
        """Human-readable, deterministic report. Contains no raw sensitive values."""
        if self.ok:
            return "env contract: OK"
        lines = ["env contract: FAILED"]
        lines.extend(f"missing required: {name}" for name in self.missing)
        lines.extend(f"extra undocumented: {name}" for name in self.extra)
        lines.extend(f"type error: {err.name} expected {err.expected}: {err.message}" for err in self.type_errors)
        return "\n".join(lines)


def is_sensitive_name(name: str) -> bool:
    """True when the key name looks like it holds a secret."""
    compact = re.sub(r"[^A-Za-z0-9]", "", name).upper()
    return any(fragment in compact for fragment in _SENSITIVE_FRAGMENTS)


def mask_value(name: str, value: str) -> str:
    """Return ``value`` unchanged for non-sensitive names, ``MASK`` otherwise."""
    return MASK if is_sensitive_name(name) else value


def _split_value(raw: str, line_no: int) -> tuple[str, str | None]:
    """Split the text after ``=`` into (value, annotation-comment or None)."""
    text = raw.strip()
    if text[:1] in ("'", '"'):
        quote = text[0]
        end = text.find(quote, 1)
        if end < 0:
            raise EnvContractError(f"line {line_no}: unterminated quoted value")
        value = text[1:end]
        rest = text[end + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise EnvContractError(f"line {line_no}: unexpected text after quoted value")
        comment = rest[1:] if rest else None
        return value, comment
    if text.startswith("#"):
        return "", text[1:]
    match = _INLINE_COMMENT.search(text)
    if match:
        return text[: match.start()].strip(), text[match.end() :]
    return text, None


def parse_env_example(text: str) -> EnvContract:
    """Parse ``.env.example`` text into an :class:`EnvContract`.

    Raises :class:`EnvContractError` for malformed lines, unknown type
    annotations, or duplicate keys.
    """
    variables: dict[str, EnvVariable] = {}
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        if "=" not in line:
            raise EnvContractError(f"line {line_no}: expected KEY=value")
        name, _, raw_value = line.partition("=")
        name = name.strip()
        if not _KEY.match(name):
            raise EnvContractError(f"line {line_no}: invalid key name")
        if name in variables:
            raise EnvContractError(f"line {line_no}: duplicate key {name}")

        value, comment = _split_value(raw_value, line_no)
        declared = "str"
        if comment is not None:
            annotation = _ANNOTATION.search(comment)
            if annotation:
                declared = annotation.group(1).lower()
                if declared not in TYPES:
                    raise EnvContractError(f"line {line_no}: unknown type annotation {declared!r}")

        sensitive = declared == "secret" or is_sensitive_name(name)
        variables[name] = EnvVariable(
            name=name,
            type=declared,
            required=value == "",
            sensitive=sensitive,
            has_default=value != "",
            line=line_no,
        )
    return EnvContract(variables=variables)


def _type_problem(var: EnvVariable, value: str) -> str | None:
    """Return a value-free message when ``value`` violates ``var.type``, else None."""
    if var.type == "int":
        if not _INT.match(value.strip()):
            return "value is not an integer (value withheld)"
    elif var.type == "bool":
        if value.strip().lower() not in _BOOL_TRUE | _BOOL_FALSE:
            return "value is not a boolean; use true/false, yes/no, on/off or 1/0 (value withheld)"
    elif var.type == "url":
        try:
            parts = urlsplit(value.strip())
            valid = bool(parts.scheme) and bool(parts.netloc)
        except ValueError:
            valid = False
        if not valid:
            return "value is not an absolute URL with scheme and host (value withheld)"
    return None


def validate_env_contract(contract: EnvContract, candidate: Mapping[str, str]) -> EnvContractReport:
    """Compare ``candidate`` with ``contract``. Never includes sensitive values in the report."""
    variables = contract.variables
    missing: list[str] = []
    type_errors: list[TypeMismatch] = []

    for name in sorted(variables):
        var = variables[name]
        raw = candidate.get(name)
        value = "" if raw is None else str(raw)
        if value == "":
            if var.required:
                missing.append(name)
            continue
        message = _type_problem(var, value)
        if message is not None:
            type_errors.append(TypeMismatch(name=name, expected=var.type, message=message))

    extra = sorted(key for key in candidate if key not in variables)
    return EnvContractReport(
        missing=tuple(missing),
        extra=tuple(extra),
        type_errors=tuple(type_errors),
    )
