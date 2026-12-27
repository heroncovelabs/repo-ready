"""Check a candidate runtime environment against a ``.env.example`` contract.

Pure standard library and deterministic: the same template and candidate
always produce the same report, with findings sorted by kind and key.

Template format
---------------
:func:`parse_env_example` reads ``KEY=VALUE`` lines (optionally prefixed with
``export``):

- blank lines and ``#`` comment lines are skipped;
- values may be single-quoted (literal) or double-quoted (``\\"`` and ``\\\\``
  escapes); an unquoted value ends at an inline `` #`` comment;
- an inline comment ``# type: int|bool|url|secret`` declares the value type.
  Without an annotation the type is ``string``.  ``secret`` marks the value as
  secret;
- every documented key is required.  Duplicate keys and malformed lines raise
  :class:`EnvExampleError`, which names the line number but never echoes the
  line text.

Validation
----------
:func:`check_env_contract` compares a candidate mapping with the template and
reports:

- ``missing``: a documented key that is absent (or ``None``) in the candidate;
- ``extra``: a candidate key that the template does not document;
- ``type``: a value that does not match its declared type.

Secret masking
--------------
Values are secret when the template annotates them ``type: secret`` or when
the key name is sensitive (contains ``password``, ``secret``, ``token``,
``apikey``, ...).  Secret values are never placed in a finding message or in
rendered output; they are shown only as :data:`MASK`.  Non-secret values are
shown in type findings so the mismatch can be fixed.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "TYPES",
    "EnvContractReport",
    "EnvExampleError",
    "EnvFinding",
    "EnvVarSpec",
    "check_env_contract",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
    "render_report",
]

MASK = "****"
TYPES = ("string", "int", "bool", "url", "secret")
KINDS = ("missing", "extra", "type")

_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_ANNOTATION = re.compile(r"#\s*type\s*:\s*([A-Za-z]+)", re.IGNORECASE)
_INT = re.compile(r"[+-]?\d+")
_BOOL_WORDS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})

# Fragments of a compacted (lower-cased, alphanumeric-only) key name that mark it as sensitive.
_SENSITIVE_FRAGMENTS = (
    "accesskey",
    "apikey",
    "credential",
    "passwd",
    "password",
    "privatekey",
    "secret",
    "token",
)


class EnvExampleError(ValueError):
    """Raised for a malformed ``.env.example`` template."""


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented variable: its ``name``, template ``default``, ``type``, ``secret`` flag and 1-based ``line``."""

    name: str
    default: str
    type: str
    secret: bool
    line: int


@dataclass(frozen=True)
class EnvFinding:
    """One problem: ``kind`` is ``missing``, ``extra`` or ``type``; ``message`` never contains a secret value."""

    kind: str
    key: str
    message: str


@dataclass(frozen=True)
class EnvContractReport:
    """The findings for one candidate, sorted by kind then key."""

    findings: tuple[EnvFinding, ...]

    @property
    def ok(self) -> bool:
        return not self.findings


def is_sensitive_name(name: str) -> bool:
    """Return True when the key name looks like it holds a secret."""
    compact = re.sub(r"[^a-z0-9]", "", name.lower())
    return any(fragment in compact for fragment in _SENSITIVE_FRAGMENTS)


def mask_value(value: object) -> str:
    """Return the masked form used in diagnostics for a secret value."""
    return MASK


def _unquote_double(body: str) -> str:
    out: list[str] = []
    i = 0
    while i < len(body):
        ch = body[i]
        if ch == "\\" and i + 1 < len(body) and body[i + 1] in ('"', "\\"):
            out.append(body[i + 1])
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _split_value(raw: str, line: int) -> tuple[str, str]:
    """Split the text after ``=`` into (value, comment). Comment is ``""`` when absent."""
    stripped = raw.lstrip()
    if stripped[:1] in ('"', "'"):
        quote = stripped[0]
        i = 1
        while i < len(stripped):
            if quote == '"' and stripped[i] == "\\":
                i += 2
                continue
            if stripped[i] == quote:
                break
            i += 1
        else:
            raise EnvExampleError(f"line {line}: unterminated quoted value")
        body = stripped[1:i]
        value = _unquote_double(body) if quote == '"' else body
        rest = stripped[i + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise EnvExampleError(f"line {line}: unexpected text after quoted value")
        return value, rest
    match = re.search(r"(?:^|\s)#", stripped)
    if match:
        return stripped[: match.start()].strip(), stripped[match.start() :].strip()
    return stripped.strip(), ""


def parse_env_example(text: str) -> tuple[EnvVarSpec, ...]:
    """Parse a ``.env.example`` document into variable specs, in document order."""
    if not isinstance(text, str):
        raise TypeError("env example text must be a str")
    specs: list[EnvVarSpec] = []
    seen: set[str] = set()
    for number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export ") or line.startswith("export\t"):
            line = line[len("export") :].lstrip()
        name, sep, raw_value = line.partition("=")
        name = name.strip()
        if not sep or not _NAME.fullmatch(name):
            raise EnvExampleError(f"line {number}: expected KEY=VALUE with a valid key name")
        if name in seen:
            raise EnvExampleError(f"line {number}: duplicate key {name}")
        seen.add(name)
        value, comment = _split_value(raw_value, number)
        var_type = "string"
        annotation = _TYPE_ANNOTATION.search(comment)
        if annotation:
            declared = annotation.group(1).lower()
            if declared not in TYPES:
                raise EnvExampleError(f"line {number}: unknown type annotation {declared!r}")
            var_type = declared
        secret = var_type == "secret" or is_sensitive_name(name)
        specs.append(EnvVarSpec(name=name, default=value, type=var_type, secret=secret, line=number))
    return tuple(specs)


def _scalar_text(value: object) -> str | None:
    """Render a candidate value as text for type checks; None when it is not a scalar."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str):
        return value
    return None


def _type_ok(var_type: str, text: str) -> bool:
    if var_type == "string":
        return True
    if var_type == "secret":
        return text != ""
    if var_type == "int":
        return _INT.fullmatch(text) is not None
    if var_type == "bool":
        return text.lower() in _BOOL_WORDS
    if var_type == "url":
        parts = urlsplit(text)
        return bool(parts.scheme) and bool(parts.netloc)
    return False


def _describe(spec: EnvVarSpec, value: object) -> str:
    if spec.secret:
        return f"value {mask_value(value)}"
    return f"value {value!r}"


def check_env_contract(template: str, candidate: Mapping[str, Any]) -> EnvContractReport:
    """Compare ``candidate`` with the ``.env.example`` text ``template``."""
    if not isinstance(candidate, Mapping):
        raise TypeError("candidate must be a mapping")
    specs = {spec.name: spec for spec in parse_env_example(template)}
    findings: list[EnvFinding] = []
    for name in sorted(specs):
        spec = specs[name]
        value = candidate.get(name)
        if value is None:
            findings.append(EnvFinding("missing", name, f"{name}: required key is missing"))
            continue
        text = _scalar_text(value)
        if text is None:
            findings.append(
                EnvFinding("type", name, f"{name}: expected {spec.type}, got {type(value).__name__} ({mask_value(value) if spec.secret else 'non-scalar'})")
            )
            continue
        if not _type_ok(spec.type, text):
            findings.append(EnvFinding("type", name, f"{name}: expected {spec.type}, got {_describe(spec, text)}"))
    for name in sorted(str(key) for key in candidate):
        if name in specs:
            continue
        shown = mask_value(candidate[name]) if is_sensitive_name(name) else repr(candidate[name])
        findings.append(EnvFinding("extra", name, f"{name}: undocumented key ({shown})"))
    order = {kind: index for index, kind in enumerate(KINDS)}
    findings.sort(key=lambda f: (order[f.kind], f.key))
    return EnvContractReport(findings=tuple(findings))


def render_report(report: EnvContractReport) -> str:
    """Render a report as deterministic text, one finding per line."""
    if report.ok:
        return "env contract: ok\n"
    lines = [f"env contract: {len(report.findings)} finding(s)"]
    lines.extend(f"[{f.kind}] {f.message}" for f in report.findings)
    return "\n".join(lines) + "\n"
