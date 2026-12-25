"""Deterministic checker for a ``.env.example`` against a runtime environment.

Pure standard library.  :func:`parse_env_example` reads the text of a
``.env.example`` file into a tuple of :class:`EnvVarSpec`.
:func:`check_env_contract` compares a candidate mapping (for example
``os.environ``) with those specs and reports missing required keys, extra
undocumented keys and type mismatches as a :class:`ContractReport`.

Template syntax
---------------
- Blank lines and lines starting with ``#`` are comments and are skipped.
- Definitions read ``KEY=VALUE``, optionally prefixed with ``export``.
- Values may be single or double quoted.  An unquoted value ends at a
  `` #`` inline comment.
- An inline comment of the form ``# type: int|bool|url|secret`` annotates the
  variable.  Without an annotation the type is ``string`` (no value check).
- Every documented key is required.  Duplicate keys are an error.

Masking
-------
Values of ``secret``-annotated variables and of sensitive-named variables
(see :func:`is_sensitive_name`) are never printed.  The raw value of a
``url`` variable is never printed either, since it may embed credentials.
Diagnostics only ever carry the masked form produced by :func:`mask_value`.
Parse errors report line numbers, never line contents.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Iterable, Optional, Tuple
from urllib.parse import urlsplit

__all__ = [
    "ANNOTATION_TYPES",
    "MASK",
    "ContractFinding",
    "ContractReport",
    "EnvExampleError",
    "EnvVarSpec",
    "check_env_contract",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
    "render_report",
]

MASK = "<masked>"

ANNOTATION_TYPES: Tuple[str, ...] = ("int", "bool", "url", "secret")

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_ASSIGN_RE = re.compile(r"(?:export[ \t]+)?([^=\s]+)[ \t]*=(.*)\Z")
_ANNOTATION_RE = re.compile(r"#[ \t]*type[ \t]*:[ \t]*([A-Za-z]*)[ \t]*\Z", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?[0-9]+\Z")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})

_SENSITIVE_PARTS = frozenset(
    {
        "SECRET",
        "SECRETS",
        "PASSWORD",
        "PASSWORDS",
        "PASSWD",
        "PWD",
        "TOKEN",
        "TOKENS",
        "KEY",
        "KEYS",
        "APIKEY",
        "PRIVATE",
        "CREDENTIAL",
        "CREDENTIALS",
    }
)


class EnvExampleError(ValueError):
    """Raised when a ``.env.example`` template cannot be parsed."""


@dataclass(frozen=True)
class EnvVarSpec:
    """One variable documented in a ``.env.example`` file."""

    name: str
    line: int
    type: str = "string"

    @property
    def secret(self) -> bool:
        """True when the value must be masked in all diagnostics."""
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class ContractFinding:
    """A single contract violation.  ``observed`` is always masked."""

    kind: str  # "missing" | "extra" | "type"
    name: str
    message: str
    observed: Optional[str] = None


@dataclass(frozen=True)
class ContractReport:
    """Result of :func:`check_env_contract`; findings are sorted by name, kind."""

    findings: Tuple[ContractFinding, ...]

    @property
    def ok(self) -> bool:
        return not self.findings

    def by_kind(self, kind: str) -> Tuple[ContractFinding, ...]:
        return tuple(f for f in self.findings if f.kind == kind)


def is_sensitive_name(name: str) -> bool:
    """True when any ``_``-separated part of ``name`` marks a secret."""
    return any(part in _SENSITIVE_PARTS for part in name.upper().split("_"))


def mask_value(spec: EnvVarSpec, value: str) -> str:
    """Return ``value`` unless it must be hidden, in which case :data:`MASK`.

    Only ``int`` and ``bool`` values of non-sensitive variables are shown.
    """
    if spec.secret or spec.type == "url" or spec.type not in ("int", "bool"):
        return MASK
    return repr(value)


def _split_value(raw: str, lineno: int) -> Tuple[str, str]:
    """Split the right-hand side of an assignment into (value, comment)."""
    stripped = raw.lstrip(" \t")
    if stripped[:1] in ("'", '"'):
        quote = stripped[0]
        end = stripped.find(quote, 1)
        if end == -1:
            raise EnvExampleError(f"line {lineno}: unterminated quoted value")
        value = stripped[1:end]
        rest = stripped[end + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise EnvExampleError(f"line {lineno}: unexpected text after quoted value")
        return value, rest
    m = re.search(r"(^|[ \t])#", stripped)
    if m:
        return stripped[: m.start()].rstrip(), stripped[m.start() :].strip()
    return stripped.rstrip(), ""


def parse_env_example(text: str) -> Tuple[EnvVarSpec, ...]:
    """Parse ``.env.example`` text into specs, in file order.

    Raises :class:`EnvExampleError` on malformed lines, invalid names,
    unknown ``# type:`` annotations or duplicate keys.
    """
    specs = []
    seen = set()
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        m = _ASSIGN_RE.match(stripped)
        if not m:
            raise EnvExampleError(f"line {lineno}: expected KEY=VALUE")
        name, raw = m.group(1), m.group(2)
        if not _NAME_RE.match(name):
            raise EnvExampleError(f"line {lineno}: invalid variable name")
        if name in seen:
            raise EnvExampleError(f"line {lineno}: duplicate key {name!r}")
        seen.add(name)
        _value, comment = _split_value(raw, lineno)
        var_type = "string"
        if comment:
            ann = _ANNOTATION_RE.match(comment)
            if ann:
                declared = ann.group(1).lower()
                if declared not in ANNOTATION_TYPES:
                    raise EnvExampleError(f"line {lineno}: unknown type annotation")
                var_type = declared
        specs.append(EnvVarSpec(name=name, line=lineno, type=var_type))
    return tuple(specs)


def _type_error(spec: EnvVarSpec, value: str) -> Optional[str]:
    t = spec.type
    if t == "string":
        return None
    if t == "int":
        return None if _INT_RE.match(value) else "expected int"
    if t == "bool":
        return None if value.strip().lower() in _BOOL_VALUES else "expected bool"
    if t == "url":
        try:
            parts = urlsplit(value)
        except ValueError:
            return "expected url"
        return None if parts.scheme and parts.netloc else "expected url"
    if t == "secret":
        return None if value else "expected non-empty secret"
    return None


def check_env_contract(
    specs: Iterable[EnvVarSpec], candidate: Mapping[str, str]
) -> ContractReport:
    """Compare ``candidate`` with ``specs`` and return a :class:`ContractReport`.

    Every documented key is required.  Undocumented keys in ``candidate`` are
    reported without their values.  Type mismatches report a masked observed
    value (see :func:`mask_value`).
    """
    spec_list = list(specs)
    documented = {s.name for s in spec_list}
    findings = []
    for spec in spec_list:
        if spec.name not in candidate:
            findings.append(
                ContractFinding("missing", spec.name, f"required variable {spec.name} is not set")
            )
            continue
        value = str(candidate[spec.name])
        problem = _type_error(spec, value)
        if problem:
            findings.append(
                ContractFinding(
                    "type",
                    spec.name,
                    f"{spec.name}: {problem}",
                    observed=mask_value(spec, value),
                )
            )
    for name in candidate:
        if name not in documented:
            findings.append(
                ContractFinding("extra", name, f"undocumented variable {name} is set")
            )
    findings.sort(key=lambda f: (f.name, f.kind))
    return ContractReport(findings=tuple(findings))


def render_report(report: ContractReport) -> str:
    """Render a report as text.  Contains only masked values."""
    if report.ok:
        return "env contract: OK"
    lines = [f"env contract: {len(report.findings)} problem(s)"]
    for f in report.findings:
        suffix = f" (observed {f.observed})" if f.observed is not None else ""
        lines.append(f"- [{f.kind}] {f.message}{suffix}")
    return "\n".join(lines)
