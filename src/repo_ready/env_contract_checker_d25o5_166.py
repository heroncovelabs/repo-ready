"""Check a runtime environment mapping against a ``.env.example`` contract.

``parse_env_example(text)`` reads a ``.env.example`` file and returns the
documented variables as ``EnvVar`` records. Supported syntax:

- blank lines and ``#`` comment lines;
- an optional ``export`` prefix;
- unquoted, single-quoted and double-quoted values;
- inline comments after a value, which may carry a type annotation
  ``# type: int|bool|url|secret``.

A documented variable with an empty default is required. A variable is
secret when it is annotated ``type: secret`` or its name looks sensitive
(``PASSWORD``, ``TOKEN``, ``SECRET``, ``API_KEY``, ...).

``check_env(contract, candidate)`` compares a candidate mapping with the
contract and reports missing required keys, extra undocumented keys and type
mismatches. Every diagnostic is rendered through ``mask_value`` for secret
variables and never includes values of extra keys, so raw secrets cannot leak
into ``render_report`` output. Only the standard library is used and results
are deterministic.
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
    "EnvVar",
    "Finding",
    "ContractReport",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
    "check_env",
    "render_report",
]

MASK = "********"
ENV_TYPES = frozenset({"str", "int", "bool", "url", "secret"})

_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]*$")
_TYPE_ANNOTATION_RE = re.compile(r"^type\s*:\s*(?P<type>[A-Za-z]+)\b", re.IGNORECASE)
_INT_RE = re.compile(r"^[+-]?\d+$")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_FRAGMENTS = ("PASSWORD", "PASSWD", "SECRET", "TOKEN", "API_KEY", "APIKEY", "PRIVATE_KEY", "ACCESS_KEY", "CREDENTIAL")


class EnvContractError(ValueError):
    """Raised when a ``.env.example`` file cannot be parsed."""


@dataclass(frozen=True)
class EnvVar:
    """One documented variable from a ``.env.example`` file."""

    name: str
    default: str
    type: str
    line: int

    @property
    def required(self) -> bool:
        return self.default == ""

    @property
    def secret(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class Finding:
    """One contract violation. ``detail`` never contains a secret value."""

    kind: str  # "missing", "extra" or "type"
    name: str
    detail: str


@dataclass(frozen=True)
class ContractReport:
    findings: tuple[Finding, ...] = field(default_factory=tuple)

    @property
    def ok(self) -> bool:
        return not self.findings


def is_sensitive_name(name: str) -> bool:
    """Return True when an environment variable name looks like a secret."""
    upper = name.upper()
    return any(fragment in upper for fragment in _SENSITIVE_FRAGMENTS)


def mask_value(name: str, value: str, *, secret: bool | None = None) -> str:
    """Return ``value`` unchanged for plain variables, or ``MASK`` for secrets.

    The mask has a fixed length so it does not reveal the length of the value.
    """
    is_secret = is_sensitive_name(name) if secret is None else secret
    return MASK if is_secret else value


def _split_comment(rest: str, line_no: int) -> tuple[str, str | None]:
    """Split the text after ``=`` into (raw value, comment text or None)."""
    rest = rest.lstrip()
    if rest[:1] in ("'", '"'):
        quote = rest[0]
        end = rest.find(quote, 1)
        if end == -1:
            raise EnvContractError(f"line {line_no}: unterminated quoted value")
        value = rest[1:end]
        tail = rest[end + 1 :].strip()
        if tail == "":
            return value, None
        if tail.startswith("#"):
            return value, tail[1:].strip()
        raise EnvContractError(f"line {line_no}: unexpected text after quoted value")
    if rest.startswith("#"):
        return "", rest[1:].strip()
    match = re.search(r"\s#", rest)
    if match is None:
        return rest.strip(), None
    return rest[: match.start()].strip(), rest[match.end() :].strip()


def parse_env_example(text: str) -> dict[str, EnvVar]:
    """Parse ``.env.example`` text into a mapping of name to ``EnvVar``.

    Raises ``EnvContractError`` (with a line number, never a line's content)
    for malformed lines, unknown type annotations and duplicate names.
    """
    variables: dict[str, EnvVar] = {}
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        name, sep, rest = line.partition("=")
        name = name.strip()
        if not sep or not _KEY_RE.match(name):
            raise EnvContractError(f"line {line_no}: expected KEY=value")
        if name in variables:
            raise EnvContractError(f"line {line_no}: duplicate key {name}")
        default, comment = _split_comment(rest, line_no)
        var_type = "str"
        if comment is not None:
            annotation = _TYPE_ANNOTATION_RE.match(comment)
            if annotation is not None:
                declared = annotation.group("type").lower()
                if declared not in ENV_TYPES:
                    raise EnvContractError(f"line {line_no}: unknown type annotation {declared!r}")
                var_type = declared
        variables[name] = EnvVar(name=name, default=default, type=var_type, line=line_no)
    return variables


def _type_error(var: EnvVar, value: str) -> str | None:
    """Return a message when ``value`` does not satisfy the variable type."""
    if var.type == "int":
        if not _INT_RE.match(value):
            return "expected int"
    elif var.type == "bool":
        if value.strip().lower() not in _BOOL_VALUES:
            return "expected bool (true/false, 1/0, yes/no, on/off)"
    elif var.type == "url":
        parts = urlsplit(value)
        if parts.scheme.lower() not in ("http", "https") or not parts.netloc:
            return "expected http(s) url"
    return None


def check_env(contract: Mapping[str, EnvVar], candidate: Mapping[str, str]) -> ContractReport:
    """Compare a candidate environment mapping with a parsed contract.

    - ``missing``: a required variable is absent or empty;
    - ``extra``: the candidate defines a name the contract does not document;
    - ``type``: a non-empty value fails its declared type.
    Findings are sorted by (kind, name) so output is deterministic.
    """
    findings: list[Finding] = []
    for name in sorted(contract):
        var = contract[name]
        value = candidate.get(name)
        if value is None or value == "":
            if var.required:
                findings.append(Finding("missing", name, "required variable is not set"))
            continue
        problem = _type_error(var, str(value))
        if problem is not None:
            shown = mask_value(name, str(value), secret=var.secret)
            findings.append(Finding("type", name, f"{problem}; got {shown}"))
    for name in sorted(set(candidate) - set(contract)):
        findings.append(Finding("extra", name, "variable is not documented in .env.example"))
    order = {"missing": 0, "extra": 1, "type": 2}
    findings.sort(key=lambda f: (order[f.kind], f.name))
    return ContractReport(tuple(findings))


def render_report(report: ContractReport) -> str:
    """Render a report as plain text. Secret values are never printed."""
    if report.ok:
        return "env contract: ok"
    lines = [f"env contract: {len(report.findings)} problem(s)"]
    for finding in report.findings:
        lines.append(f"- [{finding.kind}] {finding.name}: {finding.detail}")
    return "\n".join(lines)
