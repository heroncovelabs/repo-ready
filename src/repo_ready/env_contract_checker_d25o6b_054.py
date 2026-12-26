"""Check a runtime environment mapping against a ``.env.example`` contract.

``parse_env_example(text)`` reads a dotenv-style template and returns one
``EnvSpec`` per key. Supported syntax:

- blank lines and full-line ``#`` comments;
- an optional ``export `` prefix;
- unquoted, single-quoted and double-quoted values; a `` #`` starts an inline
  comment outside quotes;
- an inline type annotation ``# type: int|bool|url|secret`` on the key's line.

A key whose example value is empty is *required*; a key with a non-empty
example value is optional and that value is its documented default. Keys
annotated ``secret`` or whose name looks sensitive (``PASSWORD``, ``TOKEN``,
``API_KEY``, ...) are secret.

``check_env_contract(example_text, candidate)`` compares a candidate mapping
with the contract and reports missing required keys, extra undocumented keys
and type mismatches. Diagnostics never contain raw values: secret values are
replaced by ``MASK`` and non-secret values are not echoed at all, only the
expected type. Output is sorted, so reports are deterministic. Only the Python
standard library is used.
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
    "EnvSpec",
    "Finding",
    "ContractReport",
    "parse_env_example",
    "check_env_contract",
    "is_sensitive_name",
]

MASK = "********"
ENV_TYPES = frozenset({"int", "bool", "url", "secret"})

# Fragments of a compacted (upper-case, alphanumeric-only) key name that mark it as sensitive.
_SENSITIVE_FRAGMENTS = ("ACCESSKEY", "APIKEY", "CREDENTIAL", "PASSWD", "PASSWORD", "PRIVATEKEY", "SECRET", "TOKEN")

_KEY = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]*$")
_ANNOTATION = re.compile(r"#\s*type\s*:\s*([A-Za-z]+)\s*$")
_INT = re.compile(r"^[+-]?\d+$")
_BOOL_WORDS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})


class EnvContractError(ValueError):
    """Raised when a ``.env.example`` file cannot be parsed."""


@dataclass(frozen=True)
class EnvSpec:
    key: str
    default: str
    type: str | None
    required: bool
    secret: bool
    line: int


@dataclass(frozen=True)
class Finding:
    kind: str  # "missing", "extra" or "type"
    key: str
    message: str


@dataclass
class ContractReport:
    findings: list[Finding] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.findings

    def render(self) -> str:
        if self.ok:
            return "env contract: ok"
        lines = [f"env contract: {len(self.findings)} problem(s)"]
        lines.extend(f"- [{f.kind}] {f.key}: {f.message}" for f in self.findings)
        return "\n".join(lines)


def is_sensitive_name(key: str) -> bool:
    """Return True when an environment key name looks like it holds a secret."""
    compact = re.sub(r"[^A-Z0-9]", "", key.upper())
    return any(fragment in compact for fragment in _SENSITIVE_FRAGMENTS)


def _split_value(raw: str, lineno: int) -> tuple[str, str | None]:
    """Split the text after ``=`` into (value, inline comment or None)."""
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        quote = raw[0]
        end = raw.find(quote, 1)
        if end == -1:
            raise EnvContractError(f"line {lineno}: unterminated quoted value")
        value = raw[1:end]
        rest = raw[end + 1 :].strip()
        if not rest:
            return value, None
        if not rest.startswith("#"):
            raise EnvContractError(f"line {lineno}: unexpected text after quoted value")
        return value, rest
    match = re.search(r"(?:^|\s)#", raw)
    if match is None:
        return raw, None
    return raw[: match.start()].strip(), raw[match.start() :].strip()


def parse_env_example(text: str) -> dict[str, EnvSpec]:
    """Parse ``.env.example`` text into a mapping of key name to ``EnvSpec``."""
    specs: dict[str, EnvSpec] = {}
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[len("export ") :].lstrip()
        if "=" not in stripped:
            raise EnvContractError(f"line {lineno}: expected KEY=VALUE")
        key, raw_value = stripped.split("=", 1)
        key = key.strip()
        if not _KEY.match(key):
            raise EnvContractError(f"line {lineno}: invalid key {key!r}")
        if key in specs:
            raise EnvContractError(f"line {lineno}: duplicate key {key}")
        value, comment = _split_value(raw_value, lineno)
        env_type: str | None = None
        if comment is not None:
            annotation = _ANNOTATION.search(comment)
            if annotation is not None:
                env_type = annotation.group(1).lower()
                if env_type not in ENV_TYPES:
                    raise EnvContractError(f"line {lineno}: unknown type annotation {env_type!r}")
        secret = env_type == "secret" or is_sensitive_name(key)
        specs[key] = EnvSpec(
            key=key,
            default=value,
            type=env_type,
            required=value == "",
            secret=secret,
            line=lineno,
        )
    return specs


def _type_error(spec: EnvSpec, value: str) -> str | None:
    """Return a message when ``value`` does not satisfy the spec's type, else None."""
    if spec.type is None or spec.type == "secret":
        return None
    if spec.type == "int":
        return None if _INT.match(value) else "expected int"
    if spec.type == "bool":
        return None if value.strip().lower() in _BOOL_WORDS else "expected bool (true/false, 1/0, yes/no, on/off)"
    if spec.type == "url":
        try:
            parts = urlsplit(value)
        except ValueError:
            return "expected url"
        return None if parts.scheme and parts.netloc else "expected url"
    return None


def check_env_contract(example_text: str, candidate: Mapping[str, str]) -> ContractReport:
    """Compare ``candidate`` with the contract in ``example_text``.

    Raw values never appear in the returned findings: secret values are shown
    as ``MASK`` and other values are withheld.
    """
    specs = parse_env_example(example_text)
    report = ContractReport()
    for key in sorted(specs):
        spec = specs[key]
        value = candidate.get(key)
        if value is None or value == "":
            if spec.required:
                report.findings.append(Finding("missing", key, "required key is not set"))
            continue
        problem = _type_error(spec, value)
        if problem is not None:
            shown = MASK if spec.secret else "value withheld"
            report.findings.append(Finding("type", key, f"{problem} (got {shown})"))
    for key in sorted(set(candidate) - set(specs)):
        report.findings.append(Finding("extra", key, "key is not documented in .env.example"))
    report.findings.sort(key=lambda f: (f.key, f.kind))
    return report
