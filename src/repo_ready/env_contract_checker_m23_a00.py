"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` reads the
template text into :class:`EnvVar` records; :func:`check_env_contract` compares
a candidate mapping with them and returns a :class:`ContractCheckResult`.

Template syntax
---------------
Blank lines and ``#`` comments are skipped.  Other lines read ``KEY=VALUE``,
optionally prefixed with ``export``.  Values may be single or double quoted
(double quotes accept ``\\"`` and ``\\\\`` escapes); an unquoted value ends at
an inline `` #`` comment.  An inline comment ``# type: int|bool|url|secret``
declares the type of the variable; without it the type is ``string``.  A
``secret`` type, or any name containing a sensitive word (see
:data:`SENSITIVE_NAME_PATTERN`), marks the variable as sensitive.

Every documented variable is required.  Malformed lines, unknown type
annotations and duplicate keys raise :class:`EnvExampleError` naming the line
number only, never the content.

Diagnostics
-----------
Findings have a ``kind`` (one of :data:`KINDS`), the ``key`` concerned and a
``message``.  Sensitive values are replaced by :data:`MASK` everywhere; no
finding or message ever contains a raw sensitive value.  Findings are sorted by
kind in :data:`KINDS` order, then by key.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit

__all__ = [
    "KINDS",
    "MASK",
    "TYPES",
    "ContractCheckResult",
    "ContractFinding",
    "EnvExampleError",
    "EnvVar",
    "check_env_contract",
    "format_findings",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
]

#: Declarable types from the inline ``# type:`` annotation.
TYPES = ("int", "bool", "url", "secret")

#: Finding kinds, in report order.
KINDS = ("missing", "extra", "type")

#: Replacement shown instead of any sensitive value.
MASK = "********"

#: Names matching this pattern (case-insensitive) are treated as sensitive.
SENSITIVE_NAME_PATTERN = re.compile(
    r"PASS|PWD|SECRET|TOKEN|KEY|PRIVATE|CREDENTIAL|AUTH|COOKIE"
)

_NAME_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)")
_INLINE_COMMENT_RE = re.compile(r"(^|\s)#")
_ANNOTATION_RE = re.compile(r"#\s*type:\s*([A-Za-z]+)", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?[0-9]+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})


class EnvExampleError(ValueError):
    """Raised for a malformed ``.env.example`` line, reporting its line number."""


@dataclass(frozen=True)
class EnvVar:
    """A variable documented in a ``.env.example`` template."""

    name: str
    value: str
    type: str
    secret: bool
    line: int


@dataclass(frozen=True)
class ContractFinding:
    """One mismatch between the template and a candidate mapping."""

    kind: str
    key: str
    message: str


@dataclass(frozen=True)
class ContractCheckResult:
    """The sorted findings of a contract check."""

    findings: tuple[ContractFinding, ...] = field(default=())

    @property
    def ok(self) -> bool:
        """True when there are no findings."""
        return not self.findings


def is_sensitive_name(name: str) -> bool:
    """Return True when a variable name contains a sensitive word."""
    return SENSITIVE_NAME_PATTERN.search(name.upper()) is not None


def mask_value(name: str, value: str, secret: bool = False) -> str:
    """Return :data:`MASK` for sensitive variables, else the value quoted."""
    if secret or is_sensitive_name(name):
        return MASK
    return f"'{value}'"


def _parse_value(rest: str, line: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, comment)``."""
    rest = rest.lstrip()
    if rest[:1] in ('"', "'"):
        quote = rest[0]
        i = 1
        while i < len(rest):
            ch = rest[i]
            if ch == "\\" and quote == '"' and i + 1 < len(rest):
                i += 2
                continue
            if ch == quote:
                break
            i += 1
        else:
            raise EnvExampleError(f"line {line}: unterminated quoted value")
        inner = rest[1:i]
        if quote == '"':
            inner = re.sub(r'\\(["\\])', r"\1", inner)
        after = rest[i + 1 :].strip()
        if after and not after.startswith("#"):
            raise EnvExampleError(f"line {line}: unexpected text after quoted value")
        return inner, after
    match = _INLINE_COMMENT_RE.search(rest)
    if match:
        return rest[: match.start()].strip(), rest[match.start() :].strip()
    return rest.strip(), ""


def parse_env_example(text: str) -> tuple[EnvVar, ...]:
    """Parse ``.env.example`` text into variables in file order.

    Raises :class:`EnvExampleError` for malformed lines, unknown ``# type:``
    annotations and duplicate keys.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    variables: list[EnvVar] = []
    seen: set[str] = set()
    for line_no, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export ") or stripped.startswith("export\t"):
            stripped = stripped[len("export") :].lstrip()
        match = _NAME_RE.match(stripped)
        if match is None:
            raise EnvExampleError(f"line {line_no}: expected KEY=VALUE")
        name = match.group(1)
        value, comment = _parse_value(match.group(2), line_no)
        declared = _ANNOTATION_RE.search(comment)
        type_name = "string"
        if declared is not None:
            annotation = declared.group(1).lower()
            if annotation not in TYPES:
                raise EnvExampleError(f"line {line_no}: unknown type annotation")
            type_name = annotation
        if name in seen:
            raise EnvExampleError(f"line {line_no}: duplicate key")
        seen.add(name)
        secret = type_name == "secret" or is_sensitive_name(name)
        variables.append(EnvVar(name, value, type_name, secret, line_no))
    return tuple(variables)


def _matches_type(type_name: str, value: str) -> bool:
    """Return whether a non-empty value satisfies a declared type."""
    if type_name == "int":
        return _INT_RE.fullmatch(value) is not None
    if type_name == "bool":
        return value.lower() in _BOOL_VALUES
    if type_name == "url":
        if any(ch.isspace() for ch in value):
            return False
        parts = urlsplit(value)
        return bool(parts.scheme and parts.netloc)
    return True


def check_env_contract(
    template: str, candidate: Mapping[str, str]
) -> ContractCheckResult:
    """Compare a candidate environment mapping with a ``.env.example`` text.

    A key whose candidate value is missing or empty counts as missing.
    Reports missing required keys, extra undocumented keys and values that do
    not match their declared type.  Raises :class:`TypeError` when the
    candidate is not a mapping of strings.
    """
    if not isinstance(candidate, Mapping):
        raise TypeError("candidate must be a mapping")
    for key, value in candidate.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("candidate keys and values must be str")
    documented = parse_env_example(template)
    names = {var.name for var in documented}
    findings: list[ContractFinding] = []
    for var in documented:
        value = candidate.get(var.name, "")
        if value == "":
            findings.append(
                ContractFinding(
                    "missing", var.name, f"{var.name}: required but not set"
                )
            )
        elif not _matches_type(var.type, value):
            shown = mask_value(var.name, value, var.secret)
            findings.append(
                ContractFinding(
                    "type",
                    var.name,
                    f"{var.name}: expected {var.type}, got {shown}",
                )
            )
    for key in candidate:
        if key not in names:
            findings.append(
                ContractFinding("extra", key, f"{key}: not documented in template")
            )
    order = {kind: index for index, kind in enumerate(KINDS)}
    findings.sort(key=lambda f: (order[f.kind], f.key))
    return ContractCheckResult(tuple(findings))


def format_findings(result: ContractCheckResult) -> str:
    """Render findings one per line, or a success line when there are none."""
    if result.ok:
        return "env contract: ok"
    return "\n".join(f"[{f.kind}] {f.message}" for f in result.findings)
