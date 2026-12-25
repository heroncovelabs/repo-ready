"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into :class:`EnvVarSpec` entries and
:func:`check_env_contract` compares a candidate mapping (usually
``os.environ``) with them, returning an :class:`EnvContractReport` whose
findings are sorted by key and kind:

- ``missing``: a required documented key is absent from the candidate;
- ``extra``: the candidate holds a key the contract does not document;
- ``type_mismatch``: a value does not match the key's annotated type.

The ``.env.example`` format
---------------------------
One ``KEY=VALUE`` assignment per line, optionally prefixed with ``export``.
Blank lines and lines starting with ``#`` are ignored.  A value may be wrapped
in single or double quotes, in which case ``#`` inside the quotes is literal;
in an unquoted value an inline comment starts at a ``#`` that opens the value
or follows whitespace.  The inline comment may annotate the key::

    PORT=8080            # type: int
    DEBUG=false          # type: bool, optional
    API_URL="https://example.test"  # type: url
    API_TOKEN=           # type: secret

Supported types are ``int``, ``bool``, ``url``, ``secret`` and ``str`` (the
default).  Every documented key is required unless its comment contains the
word ``optional``.  Malformed lines, unknown types and duplicate keys raise
:class:`ValueError` naming the line number.

Masking
-------
Diagnostics never contain the raw value of a key annotated ``secret`` or whose
name looks sensitive (``PASSWORD``, ``TOKEN``, ``SECRET``, ``API_KEY``, ...):
such values are rendered as ``'***'``.  Credentials embedded in the userinfo of
any other URL-shaped value are masked as well.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Mapping
from urllib.parse import urlsplit

__all__ = [
    "EnvContractFinding",
    "EnvContractReport",
    "EnvVarSpec",
    "MASK",
    "check_env_contract",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
]

MASK = "***"
SUPPORTED_TYPES = frozenset({"int", "bool", "url", "secret", "str"})

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?[0-9]+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_RE = re.compile(
    r"(PASSWORD|PASSWD|PASSPHRASE|SECRET|TOKEN|API_?KEY|PRIVATE_?KEY|"
    r"ACCESS_?KEY|CREDENTIALS?|AUTH|COOKIE|SESSION|SALT|SIGNING_?KEY|DSN)",
    re.IGNORECASE,
)
_URL_USERINFO_RE = re.compile(r"^([A-Za-z][A-Za-z0-9+.-]*://)([^/@]*)@")


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key of a ``.env.example`` file."""

    name: str
    type: str = "str"
    required: bool = True
    line: int = 0
    default: str = field(default="", repr=False)

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvContractFinding:
    """A single contract violation; ``message`` is already masked."""

    kind: str
    key: str
    message: str


@dataclass(frozen=True)
class EnvContractReport:
    findings: tuple[EnvContractFinding, ...]

    @property
    def ok(self) -> bool:
        return not self.findings

    def format(self) -> str:
        if self.ok:
            return "env contract: OK"
        lines = [f"env contract: {len(self.findings)} problem(s)"]
        lines.extend(f"- [{f.kind}] {f.message}" for f in self.findings)
        return "\n".join(lines)


def is_sensitive_name(name: str) -> bool:
    """Return whether a variable name suggests it holds a credential."""
    return bool(_SENSITIVE_RE.search(name))


def mask_value(value: str, sensitive: bool) -> str:
    """Render ``value`` for diagnostics, hiding anything confidential."""
    if sensitive:
        return repr(MASK)
    return repr(_URL_USERINFO_RE.sub(rf"\g<1>{MASK}@", value))


def _split_value(raw: str, line_no: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, inline_comment)``."""
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        quote = raw[0]
        end = raw.find(quote, 1)
        if end == -1:
            raise ValueError(f"line {line_no}: unterminated quoted value")
        rest = raw[end + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise ValueError(f"line {line_no}: unexpected text after quoted value")
        return raw[1:end], rest[1:].strip()
    match = re.search(r"(^|\s)#", raw)
    if match is None:
        return raw, ""
    return raw[: match.start()].rstrip(), raw[match.end() :].strip()


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by variable name."""
    specs: dict[str, EnvVarSpec] = {}
    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[len("export ") :].lstrip()
        key, sep, raw_value = stripped.partition("=")
        key = key.strip()
        if not sep or not _KEY_RE.fullmatch(key):
            raise ValueError(f"line {line_no}: expected KEY=VALUE")
        if key in specs:
            raise ValueError(f"line {line_no}: duplicate key {key}")
        value, comment = _split_value(raw_value, line_no)
        type_match = _TYPE_RE.search(comment)
        var_type = type_match.group(1).lower() if type_match else "str"
        if var_type not in SUPPORTED_TYPES:
            raise ValueError(f"line {line_no}: unknown type {var_type!r} for {key}")
        specs[key] = EnvVarSpec(
            name=key,
            type=var_type,
            required=not _OPTIONAL_RE.search(comment),
            line=line_no,
            default=value,
        )
    return specs


def _type_error(var_type: str, value: str) -> str | None:
    """Return a description of why ``value`` is not a ``var_type``, if it is not."""
    if var_type == "int" and not _INT_RE.fullmatch(value.strip()):
        return "expected int"
    if var_type == "bool" and value.strip().lower() not in _BOOL_VALUES:
        return "expected bool (true/false/1/0/yes/no/on/off)"
    if var_type == "url":
        parts = urlsplit(value.strip())
        if not parts.scheme or not parts.netloc:
            return "expected url with scheme and host"
    if var_type == "secret" and not value:
        return "expected non-empty secret"
    return None


def check_env_contract(
    contract: str | Mapping[str, EnvVarSpec],
    env: Mapping[str, str],
) -> EnvContractReport:
    """Validate ``env`` against ``contract`` (specs or ``.env.example`` text)."""
    specs = parse_env_example(contract) if isinstance(contract, str) else contract
    findings: list[EnvContractFinding] = []
    for name, spec in specs.items():
        if name not in env:
            if spec.required:
                findings.append(
                    EnvContractFinding(
                        "missing", name, f"{name}: required key is not set"
                    )
                )
            continue
        value = env[name]
        problem = _type_error(spec.type, value)
        if problem is not None:
            shown = mask_value(value, spec.sensitive)
            findings.append(
                EnvContractFinding(
                    "type_mismatch", name, f"{name}: {problem}, got {shown}"
                )
            )
    for name in env:
        if name not in specs:
            shown = mask_value(env[name], is_sensitive_name(name))
            findings.append(
                EnvContractFinding(
                    "extra", name, f"{name}: undocumented key (value {shown})"
                )
            )
    findings.sort(key=lambda f: (f.key, f.kind))
    return EnvContractReport(tuple(findings))
