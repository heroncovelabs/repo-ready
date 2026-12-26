"""Deterministic ``.env.example`` versus runtime environment contract checker.

Pure standard library.  :func:`parse_env_example` reads the text of a
``.env.example`` file into an :class:`EnvExampleSpec`; :func:`check_env_contract`
compares a candidate runtime mapping against that spec and returns an
:class:`EnvContractCheckReport`.

Template format
---------------
- Blank lines and lines starting with ``#`` are skipped.
- Other lines read ``KEY=VALUE``, optionally prefixed with ``export``.
- Values may be single or double quoted.  An unquoted value ends at an inline
  `` #`` comment; a quoted value ends at its closing quote and anything after it
  must be empty or an inline comment.
- An inline comment may carry a type annotation ``# type: T`` where ``T`` is one
  of :data:`TYPES`.  Without an annotation the type is ``string``.
- Every documented key is required.  A key defined twice, or a malformed line,
  raises :class:`EnvExampleError` (messages give the line number, never the
  content).

Checks
------
- ``missing``: a documented key is absent from the candidate mapping.
- ``extra``: the candidate defines a key the template does not document.
- ``type``: a present value does not satisfy its declared type.

Masking
-------
A variable is *sensitive* when its type is ``secret`` or its name contains a
sensitive token (``PASSWORD``, ``SECRET``, ``TOKEN``, ``KEY``, ...) when split on
``_``.  The value of a sensitive variable never appears in any finding, message,
or rendered output; it is shown as :data:`MASK`.  Example values from the
template are never echoed at all.

Output is deterministic: findings are sorted by ``(kind, variable)``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

__all__ = [
    "KINDS",
    "MASK",
    "TYPES",
    "EnvContractCheckReport",
    "EnvContractFinding",
    "EnvExampleError",
    "EnvExampleSpec",
    "EnvVarSpec",
    "check_env_contract",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
]

#: Text that replaces every sensitive value in diagnostics.
MASK = "********"

#: Supported type annotations.
TYPES: tuple[str, ...] = ("string", "int", "bool", "url", "secret")

#: Finding kinds in output order.
KINDS: tuple[str, ...] = ("missing", "extra", "type")

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_LINE_RE = re.compile(r"\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)$")
_ANNOTATION_RE = re.compile(r"(?:^|\s)type:\s*([A-Za-z]+)\b")
_INT_RE = re.compile(r"[+-]?[0-9]+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_TOKENS = frozenset(
    {
        "PASSWORD",
        "PASSWD",
        "PWD",
        "SECRET",
        "TOKEN",
        "KEY",
        "APIKEY",
        "PRIVATE",
        "CREDENTIAL",
        "CREDENTIALS",
        "AUTH",
        "COOKIE",
    }
)


class EnvExampleError(ValueError):
    """Raised for a malformed ``.env.example`` template."""


@dataclass(frozen=True)
class EnvVarSpec:
    """A documented variable: its name, declared type and template line."""

    name: str
    type: str = "string"
    line: int = 0

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvExampleSpec:
    """The parsed contract: documented variables keyed by name, in template order."""

    variables: Mapping[str, EnvVarSpec] = field(default_factory=dict)

    def names(self) -> tuple[str, ...]:
        return tuple(self.variables)


@dataclass(frozen=True)
class EnvContractFinding:
    """One contract violation.  ``message`` never contains a sensitive value."""

    kind: str
    variable: str
    message: str


@dataclass(frozen=True)
class EnvContractCheckReport:
    """Findings sorted by ``(kind, variable)`` in :data:`KINDS` order."""

    findings: tuple[EnvContractFinding, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.findings

    def of_kind(self, kind: str) -> tuple[EnvContractFinding, ...]:
        return tuple(f for f in self.findings if f.kind == kind)

    def render(self) -> str:
        if self.ok:
            return "env contract OK"
        return "\n".join(f"[{f.kind}] {f.variable}: {f.message}" for f in self.findings)


def is_sensitive_name(name: str) -> bool:
    """Return True when any ``_``-separated token of ``name`` is sensitive."""
    return any(token.upper() in _SENSITIVE_TOKENS for token in name.split("_"))


def mask_value(variable: EnvVarSpec | str, value: Any) -> str:
    """Return the diagnostic rendering of ``value`` for ``variable``."""
    sensitive = (
        variable.sensitive if isinstance(variable, EnvVarSpec) else is_sensitive_name(variable)
    )
    if sensitive:
        return MASK
    return repr(value)


def _split_value(raw: str, line_no: int) -> tuple[str, str]:
    """Split the text after ``=`` into (value, trailing inline comment)."""
    text = raw.lstrip()
    if text[:1] in ("'", '"'):
        quote = text[0]
        end = text.find(quote, 1)
        if end == -1:
            raise EnvExampleError(f"line {line_no}: unterminated quoted value")
        value = text[1:end]
        rest = text[end + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise EnvExampleError(f"line {line_no}: unexpected text after quoted value")
        return value, rest[1:] if rest else ""
    match = re.search(r"(?:^|\s)#", text)
    if match is None:
        return text.strip(), ""
    value = text[: match.start()].strip()
    comment = text[match.end() :]
    return value, comment


def parse_env_example(text: str) -> EnvExampleSpec:
    """Parse ``.env.example`` text into an :class:`EnvExampleSpec`.

    Raises :class:`EnvExampleError` for malformed lines, duplicate keys, or an
    unknown ``# type:`` annotation.
    """
    variables: dict[str, EnvVarSpec] = {}
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE_RE.match(raw_line)
        if match is None:
            raise EnvExampleError(f"line {line_no}: malformed entry")
        name, raw_value = match.group(1), match.group(2)
        _, comment = _split_value(raw_value, line_no)
        annotation = _ANNOTATION_RE.search(comment)
        type_name = "string"
        if annotation is not None:
            type_name = annotation.group(1).lower()
            if type_name not in TYPES:
                raise EnvExampleError(
                    f"line {line_no}: unknown type annotation (expected one of {', '.join(TYPES)})"
                )
        if name in variables:
            raise EnvExampleError(f"line {line_no}: duplicate key")
        variables[name] = EnvVarSpec(name=name, type=type_name, line=line_no)
    return EnvExampleSpec(variables=variables)


def _type_error(value: str, type_name: str) -> str | None:
    """Return a reason the value fails ``type_name``, or None when it conforms."""
    if type_name == "int":
        return None if _INT_RE.fullmatch(value) else "expected an integer"
    if type_name == "bool":
        return None if value.lower() in _BOOL_VALUES else "expected a boolean"
    if type_name == "url":
        parts = urlsplit(value)
        return None if parts.scheme and parts.netloc else "expected a URL with scheme and host"
    if type_name == "secret":
        return None if value else "expected a non-empty secret"
    return None


def check_env_contract(spec: EnvExampleSpec, candidate: Mapping[str, Any]) -> EnvContractCheckReport:
    """Compare ``candidate`` with ``spec`` and return the sorted report."""
    findings: list[EnvContractFinding] = []
    for name, var in spec.variables.items():
        if name not in candidate:
            findings.append(
                EnvContractFinding("missing", name, "required variable is not set")
            )
            continue
        value = candidate[name]
        text = "" if value is None else str(value)
        reason = _type_error(text, var.type)
        if reason is not None:
            findings.append(
                EnvContractFinding(
                    "type",
                    name,
                    f"{reason} (declared type {var.type}; value {mask_value(var, text)})",
                )
            )
    for name in sorted(set(candidate) - set(spec.variables)):
        findings.append(
            EnvContractFinding("extra", name, "variable is not documented in .env.example")
        )
    order = {kind: i for i, kind in enumerate(KINDS)}
    findings.sort(key=lambda f: (order[f.kind], f.variable))
    return EnvContractCheckReport(findings=tuple(findings))
