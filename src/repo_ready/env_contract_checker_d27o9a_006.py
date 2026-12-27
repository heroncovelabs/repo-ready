"""Check a runtime environment mapping against an ``.env.example`` contract.

``parse_env_example(text)`` reads a dotenv-style template and returns the
declared variables as ``EnvVar`` records. Supported syntax:

- blank lines and ``#`` comment lines; an optional ``export `` prefix;
- unquoted, single-quoted and double-quoted values, with a trailing ``# ...``
  comment after the value;
- inline type annotations in that comment: ``# type: int|bool|url|secret``.

A variable with an empty default is *required*; one with a non-empty default is
optional. Annotated or sensitive-named variables are masked.

``check_env_contract(example_text, candidate)`` compares a candidate mapping
with the template and reports missing required keys, extra undocumented keys
and values that do not match the declared type. Results are sorted, so the
output is deterministic.

Every diagnostic goes through ``mask_value``: values of ``secret``-annotated
variables and of variables whose name looks sensitive (``PASSWORD``,
``API_KEY``, ``*_TOKEN``, ...) are replaced by ``REDACTED`` in all messages.
Only the Python standard library is used.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit

__all__ = [
    "REDACTED",
    "EnvContractError",
    "EnvFinding",
    "EnvReport",
    "EnvVar",
    "check_env_contract",
    "format_report",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
]

REDACTED = "[REDACTED]"
VALID_TYPES = frozenset({"int", "bool", "url", "secret"})

_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]*$")
_TYPE_ANNOTATION_RE = re.compile(r"#\s*type:\s*(?P<type>[A-Za-z]+)\b", re.IGNORECASE)
_INT_RE = re.compile(r"^[+-]?\d+$")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_URL_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*$")

# Fragments of a compacted (lower-cased, alphanumeric-only) variable name marking it as sensitive.
_SENSITIVE_FRAGMENTS = (
    "accesskey",
    "apikey",
    "credential",
    "passwd",
    "password",
    "privatekey",
    "secret",
    "sessionkey",
    "token",
)


class EnvContractError(ValueError):
    """Raised when an ``.env.example`` file is malformed."""


@dataclass(frozen=True)
class EnvVar:
    """One variable declared in an ``.env.example`` file."""

    name: str
    default: str
    type: str | None
    line: int

    @property
    def required(self) -> bool:
        return self.default == ""

    @property
    def secret(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvFinding:
    """A single contract violation. ``message`` never contains a masked raw value."""

    kind: str  # "missing" | "extra" | "type"
    name: str
    message: str


@dataclass
class EnvReport:
    findings: list[EnvFinding] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.findings

    def by_kind(self, kind: str) -> list[EnvFinding]:
        return [f for f in self.findings if f.kind == kind]


def is_sensitive_name(name: str) -> bool:
    """Return True when a variable name looks like it holds a credential."""
    compact = re.sub(r"[^a-z0-9]", "", name.lower())
    if any(fragment in compact for fragment in _SENSITIVE_FRAGMENTS):
        return True
    tokens = [t for t in re.split(r"[^a-z0-9]+", name.lower()) if t]
    return bool(tokens) and tokens[-1] in {"key", "pass", "pwd"}


def mask_value(name: str, value: str, secret: bool = False) -> str:
    """Return the value to show in diagnostics: ``REDACTED`` if secret or sensitive."""
    if secret or is_sensitive_name(name):
        return REDACTED
    return value


def _parse_value(raw: str, lineno: int) -> tuple[str, str]:
    """Split the text after ``=`` into (value, comment-or-empty)."""
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        quote = raw[0]
        end = raw.find(quote, 1)
        if end == -1:
            raise EnvContractError(f"line {lineno}: unterminated quoted value")
        value = raw[1:end]
        rest = raw[end + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise EnvContractError(f"line {lineno}: unexpected text after quoted value")
        return value, rest
    idx = raw.find("#")
    if idx != -1 and (idx == 0 or raw[idx - 1].isspace()):
        return raw[:idx].strip(), raw[idx:]
    return raw, ""


def parse_env_example(text: str) -> dict[str, EnvVar]:
    """Parse ``.env.example`` text into a mapping of variable name to ``EnvVar``.

    Raises ``EnvContractError`` for malformed lines, unknown type annotations
    and duplicate keys.
    """
    variables: dict[str, EnvVar] = {}
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[len("export ") :].lstrip()
        if "=" not in stripped:
            raise EnvContractError(f"line {lineno}: expected KEY=VALUE")
        name, _, raw_value = stripped.partition("=")
        name = name.strip()
        if not _KEY_RE.match(name):
            raise EnvContractError(f"line {lineno}: invalid variable name {name!r}")
        if name in variables:
            raise EnvContractError(f"line {lineno}: duplicate variable {name!r}")
        value, comment = _parse_value(raw_value, lineno)
        type_name: str | None = None
        match = _TYPE_ANNOTATION_RE.search(comment)
        if match:
            type_name = match.group("type").lower()
            if type_name not in VALID_TYPES:
                raise EnvContractError(f"line {lineno}: unknown type annotation {match.group('type')!r}")
        variables[name] = EnvVar(name=name, default=value, type=type_name, line=lineno)
    return variables


def _type_error(expected: str, value: str) -> str | None:
    """Return a reason the value fails the declared type, or None when it conforms."""
    if expected == "int":
        return None if _INT_RE.match(value) else "expected an integer"
    if expected == "bool":
        return None if value.strip().lower() in _BOOL_VALUES else "expected a boolean (true/false/1/0/yes/no/on/off)"
    if expected == "url":
        if any(ch.isspace() for ch in value):
            return "expected a URL without whitespace"
        try:
            parts = urlsplit(value)
        except ValueError:
            return "expected a valid URL"
        if not _URL_SCHEME_RE.match(parts.scheme or "") or not parts.netloc:
            return "expected a URL with a scheme and host"
        return None
    return None  # "secret" accepts any non-empty value


def check_env_contract(example_text: str, candidate: Mapping[str, str]) -> EnvReport:
    """Compare ``candidate`` with the ``.env.example`` contract in ``example_text``.

    - a required variable that is absent or blank is reported as ``missing``;
    - a candidate key the template does not declare is reported as ``extra``;
    - a non-blank value that fails its declared type is reported as ``type``.

    Blank values for optional variables mean "unset" and skip the type check.
    Messages show values only through ``mask_value``.
    """
    declared = parse_env_example(example_text)
    report = EnvReport()

    for name in sorted(declared):
        var = declared[name]
        value = candidate.get(name)
        if value is None or value.strip() == "":
            if var.required:
                report.findings.append(EnvFinding("missing", name, f"{name}: required variable is missing or blank"))
            continue
        if var.type is None or var.type == "secret":
            continue
        reason = _type_error(var.type, value)
        if reason is not None:
            shown = mask_value(name, value, secret=var.secret)
            report.findings.append(EnvFinding("type", name, f"{name}: {reason} (got {shown!r}, declared type {var.type})"))

    for name in sorted(set(candidate) - set(declared)):
        report.findings.append(EnvFinding("extra", name, f"{name}: variable is not documented in .env.example"))

    report.findings.sort(key=lambda f: (f.name, f.kind))
    return report


def format_report(report: EnvReport) -> str:
    """Render a report as text. Contains no raw secret values."""
    if report.ok:
        return "env contract: OK"
    lines = [f"env contract: {len(report.findings)} issue(s)"]
    lines.extend(f"  [{f.kind}] {f.message}" for f in report.findings)
    return "\n".join(lines)
