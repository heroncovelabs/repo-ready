"""Check a runtime environment mapping against an ``.env.example`` contract.

``parse_env_example(text)`` reads a ``.env.example`` file and returns the
documented variables. Each ``KEY=value`` line may carry an inline type
annotation in its comment, ``# type: int|bool|url|secret``. Quoted values,
``export`` prefixes and full-line comments are supported.

``check_env_contract(spec, candidate)`` compares a candidate mapping (for
example ``os.environ``) with the parsed contract and reports:

- required keys that are missing or empty;
- candidate keys the contract does not document;
- values that do not match their declared type.

Sensitive values are never printed. A variable is sensitive when it is
annotated ``# type: secret`` or its name contains a sensitive fragment such
as ``PASSWORD``, ``SECRET``, ``TOKEN`` or ``API_KEY``. Every diagnostic for
such a variable shows ``MASK`` instead of the value, and the same holds for
values of other variables in the diagnostics produced by this module.

Only the Python standard library is used and results are deterministic
(findings are sorted by key, then by kind).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "ENV_TYPES",
    "EnvContractError",
    "EnvVarSpec",
    "EnvContractSpec",
    "Finding",
    "ContractReport",
    "parse_env_example",
    "check_env_contract",
    "is_sensitive_name",
    "mask_value",
]

MASK = "********"
ENV_TYPES = frozenset({"int", "bool", "url", "secret"})

# Lower-cased, alphanumeric-only fragments of a variable name that mark it as sensitive.
_SENSITIVE_FRAGMENTS = ("accesskey", "apikey", "credential", "passwd", "password", "privatekey", "secret", "token")

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_ANNOTATION_RE = re.compile(r"(?<![A-Za-z0-9_])type:\s*(?P<type>[A-Za-z]+)\b", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?\d+")
_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})
_FALSE_VALUES = frozenset({"0", "false", "no", "off"})
_URL_SCHEME_RE = re.compile(r"[a-z][a-z0-9+.-]*")


class EnvContractError(ValueError):
    """Raised when an ``.env.example`` file is malformed.

    Messages cite line numbers only, never line content, because a malformed
    line may contain a secret.
    """


@dataclass(frozen=True)
class EnvVarSpec:
    """One variable documented in ``.env.example``."""

    name: str
    type: str | None  # one of ENV_TYPES, or None for an unannotated string
    required: bool
    secret: bool
    line: int

    @property
    def sensitive(self) -> bool:
        return self.secret or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvContractSpec:
    """The parsed contract: documented variables keyed by name."""

    variables: Mapping[str, EnvVarSpec] = field(default_factory=dict)

    def __contains__(self, name: object) -> bool:
        return name in self.variables

    def __getitem__(self, name: str) -> EnvVarSpec:
        return self.variables[name]

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self.variables))


@dataclass(frozen=True)
class Finding:
    """One diagnostic. ``detail`` never contains a sensitive raw value."""

    kind: str  # "missing_required" | "extra_undocumented" | "type_mismatch"
    key: str
    detail: str


@dataclass(frozen=True)
class ContractReport:
    findings: tuple[Finding, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.findings

    def of_kind(self, kind: str) -> tuple[Finding, ...]:
        return tuple(f for f in self.findings if f.kind == kind)

    def render(self) -> str:
        if self.ok:
            return "env contract: OK"
        lines = [f"env contract: {len(self.findings)} problem(s)"]
        lines.extend(f"- [{f.kind}] {f.key}: {f.detail}" for f in self.findings)
        return "\n".join(lines)


def is_sensitive_name(name: str) -> bool:
    compact = re.sub(r"[^a-z0-9]", "", name.lower())
    return any(fragment in compact for fragment in _SENSITIVE_FRAGMENTS)


def mask_value(name: str, value: str) -> str:
    """Return the value for display: masked when the variable is sensitive."""
    return MASK if is_sensitive_name(name) else repr(value)


def _split_value(raw: str, line_no: int) -> tuple[str, str]:
    """Split the text after ``=`` into (value, comment). The comment excludes the ``#``."""
    stripped = raw.strip()
    if stripped[:1] in ("'", '"'):
        quote = stripped[0]
        end = stripped.find(quote, 1)
        if end == -1:
            raise EnvContractError(f"line {line_no}: unterminated quoted value")
        value = stripped[1:end]
        rest = stripped[end + 1 :].strip()
        if not rest:
            return value, ""
        if not rest.startswith("#"):
            raise EnvContractError(f"line {line_no}: unexpected text after quoted value")
        return value, rest[1:]
    match = re.search(r"(?:^|\s)#", stripped)
    if match is None:
        return stripped, ""
    value = stripped[: match.start()].strip()
    comment = stripped[match.end() :]
    return value, comment


def parse_env_example(text: str) -> EnvContractSpec:
    """Parse ``.env.example`` text into an :class:`EnvContractSpec`.

    A variable is required when its documented value is empty; a non-empty
    value is the documented default and makes it optional.
    """
    variables: dict[str, EnvVarSpec] = {}
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        name, sep, rest = line.partition("=")
        name = name.strip()
        if not sep or not _KEY_RE.fullmatch(name):
            raise EnvContractError(f"line {line_no}: expected KEY=value")
        if name in variables:
            raise EnvContractError(f"line {line_no}: duplicate variable {name!r}")
        value, comment = _split_value(rest, line_no)

        type_name: str | None = None
        annotation = _TYPE_ANNOTATION_RE.search(comment)
        if annotation is not None:
            type_name = annotation.group("type").lower()
            if type_name not in ENV_TYPES:
                raise EnvContractError(f"line {line_no}: unknown type annotation")

        variables[name] = EnvVarSpec(
            name=name,
            type=type_name,
            required=value == "",
            secret=type_name == "secret",
            line=line_no,
        )
    return EnvContractSpec(variables=dict(sorted(variables.items())))


def _type_error(type_name: str, value: str) -> str | None:
    """Return a reason the value does not match the type, or None when it matches."""
    if type_name == "int":
        return None if _INT_RE.fullmatch(value) else "expected an integer"
    if type_name == "bool":
        lowered = value.lower()
        return None if lowered in _TRUE_VALUES | _FALSE_VALUES else "expected a boolean"
    if type_name == "url":
        if any(ch.isspace() for ch in value):
            return "expected a URL without whitespace"
        try:
            parts = urlsplit(value)
        except ValueError:
            return "expected a URL with scheme and host"
        if not _URL_SCHEME_RE.fullmatch(parts.scheme or "") or not parts.netloc:
            return "expected a URL with scheme and host"
        return None
    if type_name == "secret":
        return "expected a non-empty secret" if value == "" else None
    return None


def check_env_contract(spec: EnvContractSpec, candidate: Mapping[str, str]) -> ContractReport:
    """Compare ``candidate`` with ``spec``; sensitive values are masked in findings."""
    findings: list[Finding] = []

    for name in spec.names():
        var = spec.variables[name]
        value = candidate.get(name)
        if value is None or value == "":
            if var.required:
                findings.append(Finding("missing_required", name, "required variable is missing or empty"))
            continue
        if var.type is None:
            continue
        reason = _type_error(var.type, value)
        if reason is not None:
            shown = mask_value(name, value)
            findings.append(Finding("type_mismatch", name, f"{reason} (type {var.type}), got {shown}"))

    for name in sorted(candidate):
        if name not in spec.variables:
            findings.append(Finding("extra_undocumented", name, "variable is not documented in .env.example"))

    findings.sort(key=lambda f: (f.key, f.kind))
    return ContractReport(findings=tuple(findings))
