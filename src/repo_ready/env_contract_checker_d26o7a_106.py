"""Check a runtime environment mapping against a ``.env.example`` contract.

``parse_env_example(text)`` reads a ``.env.example`` template into a mapping of
:class:`EnvVarSpec` records.  ``check_env_contract(text, candidate)`` compares a
candidate environment mapping with that template and reports:

- ``missing``: a required key (one whose template value is empty) is absent or empty;
- ``extra``: a candidate key the template does not document;
- ``type``: a value that does not match its ``# type:`` annotation.

Template syntax: blank lines and ``#`` comment lines are skipped; other lines are
``[export ]KEY=VALUE``.  Values may be single or double quoted.  An unquoted value
ends at a `` #`` inline comment, and the inline comment may carry a type
annotation ``# type: int|bool|url|secret``.  Keys without an annotation are
``str``-typed.

Masking: a value is sensitive when its template line is annotated ``secret`` or
its key name looks sensitive (contains ``password``, ``secret``, ``token``, ...).
Sensitive values are never rendered; every diagnostic and :func:`render_report`
output uses only key names, types and line numbers, so raw values never appear
in output.  Pure standard library; results are deterministic and sorted.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "TYPES",
    "EnvExampleError",
    "EnvVarSpec",
    "ContractFinding",
    "ContractResult",
    "check_env_contract",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
    "render_report",
]

MASK = "********"
TYPES = ("int", "bool", "url", "secret", "str")

# Fragments of a compacted (lower-cased, alphanumeric-only) key name marking it sensitive.
_SENSITIVE_FRAGMENTS = (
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

_KEY_LINE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)$")
_TYPE_ANNOTATION = re.compile(r"^type\s*:\s*(\S+)\s*$", re.IGNORECASE)
_INT = re.compile(r"[+-]?\d+")
_BOOL_WORDS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_URL_SCHEME = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*")

FindingKind = Literal["missing", "extra", "type"]


class EnvExampleError(ValueError):
    """Raised for a malformed ``.env.example`` line. Carries the line number only."""

    def __init__(self, line: int, message: str) -> None:
        super().__init__(f"line {line}: {message}")
        self.line = line


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented variable from the template."""

    name: str
    line: int
    type: str = "str"
    required: bool = True
    secret: bool = False


@dataclass(frozen=True)
class ContractFinding:
    """A contract violation. ``message`` never contains a raw value."""

    kind: FindingKind
    name: str
    message: str


@dataclass(frozen=True)
class ContractResult:
    findings: tuple[ContractFinding, ...] = field(default_factory=tuple)

    @property
    def ok(self) -> bool:
        return not self.findings


def is_sensitive_name(name: str) -> bool:
    """True when a variable name looks like it holds a credential."""
    compact = re.sub(r"[^a-z0-9]", "", name.lower())
    return any(fragment in compact for fragment in _SENSITIVE_FRAGMENTS)


def mask_value(spec: EnvVarSpec | None, name: str, value: str) -> str:
    """Return ``value`` unchanged unless it is sensitive, in which case return :data:`MASK`."""
    if (spec is not None and spec.secret) or is_sensitive_name(name):
        return MASK
    return value


def _split_value(raw: str, line: int) -> tuple[str, str | None]:
    """Split the text after ``=`` into (value, inline comment or None)."""
    stripped = raw.strip()
    if stripped[:1] in ("'", '"'):
        quote = stripped[0]
        i = 1
        chars: list[str] = []
        while i < len(stripped):
            ch = stripped[i]
            if quote == '"' and ch == "\\" and i + 1 < len(stripped):
                chars.append(stripped[i + 1])
                i += 2
                continue
            if ch == quote:
                break
            chars.append(ch)
            i += 1
        else:
            raise EnvExampleError(line, "unterminated quoted value")
        rest = stripped[i + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise EnvExampleError(line, "unexpected text after quoted value")
        return "".join(chars), (rest[1:].strip() if rest else None)
    match = re.search(r"(?:^|\s)#", stripped)
    if match is None:
        return stripped, None
    value = stripped[: match.start()].strip()
    comment = stripped[match.end() :].strip()
    return value, comment


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by variable name.

    Raises :class:`EnvExampleError` on a malformed line, an unknown ``type:``
    annotation, or a duplicate key.
    """
    specs: dict[str, EnvVarSpec] = {}
    for number, raw_line in enumerate(text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _KEY_LINE.match(raw_line)
        if match is None:
            raise EnvExampleError(number, "expected KEY=VALUE")
        name, raw_value = match.group(1), match.group(2)
        if name in specs:
            raise EnvExampleError(number, f"duplicate key {name}")
        value, comment = _split_value(raw_value, number)
        var_type = "str"
        if comment is not None:
            annotation = _TYPE_ANNOTATION.match(comment)
            if annotation is not None:
                declared = annotation.group(1).lower()
                if declared not in TYPES:
                    raise EnvExampleError(number, f"unknown type annotation {declared!r}")
                var_type = declared
        specs[name] = EnvVarSpec(
            name=name,
            line=number,
            type=var_type,
            required=(value == ""),
            secret=(var_type == "secret"),
        )
    return specs


def _type_ok(var_type: str, value: str) -> bool:
    if var_type == "int":
        return _INT.fullmatch(value.strip()) is not None
    if var_type == "bool":
        return value.strip().lower() in _BOOL_WORDS
    if var_type == "url":
        parts = urlsplit(value.strip())
        return bool(parts.scheme) and _URL_SCHEME.fullmatch(parts.scheme) is not None and bool(parts.netloc)
    if var_type == "secret":
        return value != ""
    return True


_TYPE_HINT = {
    "int": "an integer",
    "bool": "a boolean (true/false/1/0/yes/no/on/off)",
    "url": "a URL with scheme and host",
    "secret": "a non-empty secret",
}


def check_env_contract(example_text: str, candidate: Mapping[str, str]) -> ContractResult:
    """Compare ``candidate`` with the ``.env.example`` contract in ``example_text``.

    Findings are ordered: missing, then extra, then type; each sorted by name.
    Values are only ever shown through :func:`mask_value`, so sensitive ones are masked.
    """
    specs = parse_env_example(example_text)
    missing: list[ContractFinding] = []
    type_errors: list[ContractFinding] = []

    for name in sorted(specs):
        spec = specs[name]
        value = candidate.get(name)
        if value is None or (spec.required and value == ""):
            if spec.required:
                missing.append(ContractFinding("missing", name, f"required variable {name} is missing or empty"))
            continue
        if not _type_ok(spec.type, value):
            shown = mask_value(spec, name, value)
            type_errors.append(
                ContractFinding("type", name, f"{name} must be {_TYPE_HINT[spec.type]}, got {shown!r}")
            )

    extra = [
        ContractFinding("extra", name, f"{name} is not documented in .env.example")
        for name in sorted(set(candidate) - set(specs))
    ]
    return ContractResult(findings=tuple(missing + extra + type_errors))


def render_report(result: ContractResult) -> str:
    """Render findings as text. Values are never included."""
    if result.ok:
        return "env contract: ok"
    lines = [f"env contract: {len(result.findings)} problem(s)"]
    lines.extend(f"  [{f.kind}] {f.message}" for f in result.findings)
    return "\n".join(lines)
