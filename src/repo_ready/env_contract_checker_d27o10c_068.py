"""Check a runtime environment mapping against an ``.env.example`` contract.

``parse_env_example(text)`` reads a ``.env.example`` file and returns an
``EnvContract``. Supported syntax:

- blank lines and ``#`` comment lines;
- an optional ``export`` prefix;
- unquoted, double-quoted (with ``\\"``, ``\\\\``, ``\\n``, ``\\t`` escapes)
  and single-quoted (literal) values;
- inline ``# ...`` comments, which may carry annotations:
  ``# type: int|bool|url|secret`` and ``# required``.

A key is required when its example value is empty or when it is annotated
``# required``. Keys without an annotation are typed ``str``.

``check_env_contract(contract, candidate)`` compares a candidate mapping
(for example the process environment) with the contract and reports:

- ``missing-required``: a required key is absent or empty;
- ``extra-undocumented``: a candidate key the contract does not document;
- ``type-mismatch``: a non-empty value that does not fit its declared type.

Sensitive values are never printed. A key is sensitive when it is annotated
``type: secret`` or its name contains a credential fragment such as
``PASSWORD`` or ``TOKEN``; its value is replaced by ``MASKED`` in every
finding, message and rendered line. Results are sorted and deterministic.
Only the Python standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit

__all__ = [
    "MASKED",
    "EnvContract",
    "EnvContractError",
    "EnvVar",
    "Finding",
    "ContractReport",
    "check_env_contract",
    "is_sensitive_name",
    "parse_env_example",
    "render_report",
]

MASKED = "****MASKED****"

VALID_TYPES = frozenset({"str", "int", "bool", "url", "secret"})

# Fragments of a compacted (upper-cased, alphanumeric-only) key name marking it as sensitive.
_SENSITIVE_FRAGMENTS = (
    "PASSWORD",
    "PASSWD",
    "SECRET",
    "TOKEN",
    "APIKEY",
    "ACCESSKEY",
    "PRIVATEKEY",
    "CREDENTIAL",
)

_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_ASSIGN_RE = re.compile(r"^(?:export[ \t]+)?([A-Za-z_][A-Za-z0-9_]*)[ \t]*=[ \t]*(.*)$")
_TYPE_ANNOTATION_RE = re.compile(r"(?:^|[\s#])type:\s*([A-Za-z]+)\b")
_REQUIRED_ANNOTATION_RE = re.compile(r"(?:^|[\s#])required\b")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_INT_RE = re.compile(r"^[+-]?\d+$")


class EnvContractError(ValueError):
    """Raised when an ``.env.example`` file cannot be parsed.

    The message names the line number only; line content is never echoed so
    that secret values cannot leak through parse errors.
    """


@dataclass(frozen=True)
class EnvVar:
    name: str
    default: str
    type: str
    required: bool
    line: int

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvContract:
    variables: tuple[EnvVar, ...] = ()

    def get(self, name: str) -> EnvVar | None:
        for var in self.variables:
            if var.name == name:
                return var
        return None

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(var.name for var in self.variables)


@dataclass(frozen=True)
class Finding:
    code: str
    key: str
    message: str


@dataclass(frozen=True)
class ContractReport:
    findings: tuple[Finding, ...] = field(default=())

    @property
    def ok(self) -> bool:
        return not self.findings


def is_sensitive_name(name: str) -> bool:
    """Return True when an environment variable name looks like a credential."""
    compact = re.sub(r"[^A-Za-z0-9]", "", name).upper()
    return any(fragment in compact for fragment in _SENSITIVE_FRAGMENTS)


def _split_value(raw: str, line_no: int) -> tuple[str, str]:
    """Split the right-hand side of an assignment into (value, comment)."""
    raw = raw.strip()
    if raw.startswith('"'):
        chars: list[str] = []
        i = 1
        while i < len(raw):
            ch = raw[i]
            if ch == "\\" and i + 1 < len(raw):
                escapes = {"n": "\n", "t": "\t", '"': '"', "\\": "\\"}
                nxt = raw[i + 1]
                chars.append(escapes.get(nxt, "\\" + nxt))
                i += 2
                continue
            if ch == '"':
                return "".join(chars), _trailing_comment(raw[i + 1 :], line_no)
            chars.append(ch)
            i += 1
        raise EnvContractError(f"line {line_no}: unterminated double-quoted value")
    if raw.startswith("'"):
        end = raw.find("'", 1)
        if end == -1:
            raise EnvContractError(f"line {line_no}: unterminated single-quoted value")
        return raw[1:end], _trailing_comment(raw[end + 1 :], line_no)
    match = re.search(r"(?:^|\s)#", raw)
    if match is None:
        return raw.strip(), ""
    return raw[: match.start()].strip(), raw[match.start() :].lstrip()[1:]


def _trailing_comment(rest: str, line_no: int) -> str:
    rest = rest.strip()
    if not rest:
        return ""
    if not rest.startswith("#"):
        raise EnvContractError(f"line {line_no}: unexpected text after quoted value")
    return rest[1:]


def parse_env_example(text: str) -> EnvContract:
    """Parse ``.env.example`` text into an ``EnvContract``."""
    variables: list[EnvVar] = []
    seen: set[str] = set()
    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _ASSIGN_RE.match(stripped)
        if match is None:
            raise EnvContractError(f"line {line_no}: expected KEY=value")
        name, raw_value = match.group(1), match.group(2)
        if name in seen:
            raise EnvContractError(f"line {line_no}: duplicate key {name}")
        seen.add(name)
        default, comment = _split_value(raw_value, line_no)

        type_match = _TYPE_ANNOTATION_RE.search(comment)
        var_type = "str"
        if type_match is not None:
            declared = type_match.group(1).lower()
            if declared not in VALID_TYPES:
                raise EnvContractError(f"line {line_no}: unknown type annotation")
            var_type = declared
        required = default == "" or _REQUIRED_ANNOTATION_RE.search(comment) is not None
        variables.append(EnvVar(name=name, default=default, type=var_type, required=required, line=line_no))
    return EnvContract(variables=tuple(variables))


def _type_error(var: EnvVar, value: str) -> str | None:
    """Return a message when ``value`` does not fit the declared type, else None."""
    if var.type in ("str", "secret"):
        return None
    if var.type == "int":
        ok = bool(_INT_RE.match(value))
        expected = "an integer"
    elif var.type == "bool":
        ok = value.lower() in _BOOL_VALUES
        expected = "a boolean"
    elif var.type == "url":
        parts = urlsplit(value)
        ok = bool(parts.scheme) and bool(parts.netloc) and not any(c.isspace() for c in value)
        expected = "a URL with scheme and host"
    else:  # pragma: no cover - VALID_TYPES guards this
        return None
    if ok:
        return None
    shown = MASKED if var.sensitive else repr(value)
    return f"expected {expected}, got {shown}"


def check_env_contract(contract: EnvContract, candidate: Mapping[str, object]) -> ContractReport:
    """Compare a candidate environment mapping with ``contract``.

    Values are coerced with ``str``. Empty candidate values count as unset.
    """
    values = {str(k): ("" if v is None else str(v)) for k, v in candidate.items()}
    findings: list[Finding] = []

    for var in sorted(contract.variables, key=lambda v: v.name):
        value = values.get(var.name, "")
        if value == "":
            if var.required:
                findings.append(Finding("missing-required", var.name, "required variable is missing or empty"))
            continue
        problem = _type_error(var, value)
        if problem is not None:
            findings.append(Finding("type-mismatch", var.name, problem))

    documented = set(contract.names)
    for name in sorted(values):
        if name in documented:
            continue
        if is_sensitive_name(name):
            message = "undocumented variable (value masked)"
        else:
            message = f"undocumented variable with value {values[name]!r}" if values[name] else "undocumented variable"
        findings.append(Finding("extra-undocumented", name, message))

    findings.sort(key=lambda f: (f.code, f.key))
    return ContractReport(findings=tuple(findings))


def render_report(report: ContractReport) -> str:
    """Render a report as deterministic text, one finding per line."""
    if report.ok:
        return "env contract: ok"
    lines = [f"env contract: {len(report.findings)} problem(s)"]
    lines.extend(f"{f.code}: {f.key}: {f.message}" for f in report.findings)
    return "\n".join(lines)
