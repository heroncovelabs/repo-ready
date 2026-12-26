"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic: the same example text and candidate
mapping always produce the same :class:`ContractReport`.  Nothing is read from
the process environment or the filesystem.

Example format
--------------
:func:`parse_env_example` accepts ``KEY=value`` lines with:

- blank lines and full-line ``#`` comments (ignored);
- an optional ``export `` prefix;
- unquoted values, where `` #`` starts an inline comment;
- single- or double-quoted values (backslash escapes the next character), which
  may be followed by an inline comment;
- an inline type annotation ``# type: int|bool|url|secret`` (``str`` is also
  accepted and means "no format check").  Unknown annotations are errors.

Contract rules
--------------
- A documented key with an empty example value is **required**; a key with a
  non-empty example value is optional and that value is its documented default.
- An empty string in the candidate counts as unset: a required key that is
  empty is reported as missing, and an optional empty key is not type-checked.
- ``type: secret`` marks the value as secret.  Keys whose name contains a
  sensitive token (``PASSWORD``, ``SECRET``, ``TOKEN``, ``KEY``, ...) are secret
  too, whatever their annotation.

Findings
--------
- ``missing_required``: a required documented key is absent or empty.
- ``extra_undocumented``: a candidate key that the example does not document.
- ``type_mismatch``: a non-empty candidate value violates its annotated type.

Masking
-------
Diagnostics never contain the raw value of a secret or sensitive key.  Secret
values are shown as ``********``; a password inside a ``url`` value is replaced by
``********`` as well.  Other values are shown with :func:`repr`.  Messages are
built from fixed templates, so a secret value cannot leak through interpolation.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Iterable
from urllib.parse import urlsplit, urlunsplit

__all__ = [
    "EnvContractError",
    "EnvSpec",
    "Finding",
    "ContractReport",
    "MASK",
    "ALLOWED_TYPES",
    "is_sensitive_name",
    "parse_env_example",
    "mask_value",
    "check_env_contract",
    "render_report",
]

MASK = "********"
ALLOWED_TYPES = ("str", "int", "bool", "url", "secret")

_SENSITIVE_TOKENS = frozenset(
    {
        "PASSWORD",
        "PASSWD",
        "PWD",
        "SECRET",
        "TOKEN",
        "KEY",
        "APIKEY",
        "CREDENTIAL",
        "CREDENTIALS",
        "PRIVATE",
        "AUTH",
    }
)
_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_ANNOTATION_RE = re.compile(r"#\s*type:\s*(\S*)\s*$", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?\d+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_URL_SCHEME_RE = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*")


class EnvContractError(ValueError):
    """Raised for a malformed ``.env.example`` file."""


@dataclass(frozen=True)
class EnvSpec:
    """One documented variable from a ``.env.example`` file."""

    name: str
    example_value: str
    type_name: str
    required: bool
    sensitive: bool
    line: int


@dataclass(frozen=True)
class Finding:
    """One contract violation.  ``message`` never contains a raw secret."""

    kind: str
    key: str
    message: str


@dataclass(frozen=True)
class ContractReport:
    """Deterministic result of :func:`check_env_contract`."""

    findings: tuple[Finding, ...] = field(default_factory=tuple)

    @property
    def ok(self) -> bool:
        return not self.findings

    def of_kind(self, kind: str) -> tuple[Finding, ...]:
        return tuple(f for f in self.findings if f.kind == kind)


def is_sensitive_name(name: str) -> bool:
    """True when any underscore-separated token of ``name`` is sensitive."""
    return any(tok in _SENSITIVE_TOKENS for tok in name.upper().split("_"))


def _parse_quoted(rest: str, quote: str, lineno: int) -> tuple[str, str]:
    """Return ``(value, trailing)`` for a quoted value starting at ``rest``."""
    out: list[str] = []
    i = 1
    while i < len(rest):
        ch = rest[i]
        if ch == "\\" and i + 1 < len(rest):
            out.append(rest[i + 1])
            i += 2
            continue
        if ch == quote:
            return "".join(out), rest[i + 1 :]
        out.append(ch)
        i += 1
    raise EnvContractError(f"line {lineno}: unterminated quoted value")


def parse_env_example(text: str) -> dict[str, EnvSpec]:
    """Parse ``.env.example`` text into specs keyed by variable name, in file order."""
    specs: dict[str, EnvSpec] = {}
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        if "=" not in line:
            raise EnvContractError(f"line {lineno}: expected KEY=value")
        name, _, rest = line.partition("=")
        name = name.strip()
        if not _NAME_RE.fullmatch(name):
            raise EnvContractError(f"line {lineno}: invalid variable name {name!r}")
        if name in specs:
            raise EnvContractError(f"line {lineno}: duplicate key {name}")
        rest = rest.lstrip(" \t")

        if rest[:1] in ("'", '"'):
            value, trailing = _parse_quoted(rest, rest[0], lineno)
            trailing = trailing.strip()
            if trailing and not trailing.startswith("#"):
                raise EnvContractError(f"line {lineno}: unexpected text after quoted value")
            comment = trailing
        else:
            value, comment = rest, ""
            for idx in range(len(rest)):
                if rest[idx] == "#" and (idx == 0 or rest[idx - 1] in " \t"):
                    value, comment = rest[:idx].rstrip(), rest[idx:]
                    break

        type_name = "str"
        if comment:
            ann = _TYPE_ANNOTATION_RE.search(comment)
            if ann:
                type_name = ann.group(1).lower()
                if type_name not in ALLOWED_TYPES:
                    raise EnvContractError(
                        f"line {lineno}: unknown type annotation {ann.group(1)!r}"
                    )

        specs[name] = EnvSpec(
            name=name,
            example_value=value,
            type_name=type_name,
            required=value == "",
            sensitive=type_name == "secret" or is_sensitive_name(name),
            line=lineno,
        )
    return specs


def _url_without_password(value: str) -> str:
    try:
        parts = urlsplit(value)
    except ValueError:
        return MASK
    if parts.password is None:
        return value
    host = parts.hostname or ""
    if parts.port is not None:
        host = f"{host}:{parts.port}"
    netloc = f"{parts.username}:{MASK}@{host}"
    return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))


def mask_value(spec_or_name: EnvSpec | str, value: str) -> str:
    """Return a display form of ``value`` that hides secrets."""
    if isinstance(spec_or_name, EnvSpec):
        name, sensitive, type_name = spec_or_name.name, spec_or_name.sensitive, spec_or_name.type_name
    else:
        name, sensitive, type_name = spec_or_name, is_sensitive_name(spec_or_name), "str"
    if sensitive:
        return MASK
    if type_name == "url":
        return repr(_url_without_password(value))
    return repr(value)


def _type_error(value: str, type_name: str) -> bool:
    """True when a non-empty ``value`` violates ``type_name``."""
    if type_name == "int":
        return _INT_RE.fullmatch(value) is None
    if type_name == "bool":
        return value.lower() not in _BOOL_VALUES
    if type_name == "url":
        if any(ch.isspace() for ch in value):
            return True
        try:
            parts = urlsplit(value)
        except ValueError:
            return True
        return not (_URL_SCHEME_RE.fullmatch(parts.scheme or "") and (parts.netloc or parts.path))
    return False  # "str" and "secret" accept any non-empty value


def check_env_contract(example_text: str, candidate: Mapping[str, str]) -> ContractReport:
    """Compare a candidate environment mapping with the ``.env.example`` contract."""
    specs = parse_env_example(example_text)
    for key, value in candidate.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("candidate keys and values must be strings")

    findings: list[Finding] = []
    for name, spec in specs.items():
        value = candidate.get(name, "")
        if value == "":
            if spec.required:
                findings.append(
                    Finding("missing_required", name, f"{name}: required variable is missing or empty")
                )
            continue
        if spec.type_name == "secret" or spec.type_name == "str":
            continue
        if _type_error(value, spec.type_name):
            findings.append(
                Finding(
                    "type_mismatch",
                    name,
                    f"{name}: expected {spec.type_name}, got {mask_value(spec, value)}",
                )
            )

    for name in sorted(candidate):
        if name not in specs:
            shown = mask_value(name, candidate[name])
            findings.append(
                Finding("extra_undocumented", name, f"{name}: not documented in .env.example ({shown} not checked)")
            )

    order = {"missing_required": 0, "type_mismatch": 1, "extra_undocumented": 2}
    findings.sort(key=lambda f: (order[f.kind], f.key))
    return ContractReport(tuple(findings))


def render_report(report: ContractReport) -> str:
    """Render a report as deterministic text, one finding per line."""
    if report.ok:
        return "env contract: ok"
    lines = [f"env contract: {len(report.findings)} problem(s)"]
    lines.extend(f"[{f.kind}] {f.message}" for f in report.findings)
    return "\n".join(lines)
