"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into an ordered mapping of :class:`EnvVarSpec`,
and :func:`check_env_contract` validates a candidate mapping (for example
``os.environ``) against it, returning a :class:`ContractReport` whose findings
are sorted by kind and key.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Each entry is ``KEY=VALUE``, optionally prefixed with ``export``.  Keys must
  match ``[A-Za-z_][A-Za-z0-9_]*``; duplicates are rejected.
- Values may be unquoted, ``'single quoted'`` (taken literally) or
  ``"double quoted"`` (supporting ``\\"``, ``\\\\``, ``\\n`` and ``\\t``).  An
  unquoted value ends at the first ``#`` preceded by whitespace.
- An inline comment may carry a type annotation ``# type: int|bool|url|secret``
  (default ``str``) and the word ``optional`` to mark the key as not required:
  ``PORT=8080  # type: int, optional``.

Findings
--------
- ``missing``: a required key absent from the candidate mapping;
- ``undocumented``: a candidate key the contract does not declare (unless
  ``allow_undocumented=True``);
- ``type_mismatch``: a present value that does not satisfy the declared type.

Masking
-------
Diagnostics never contain a raw value of a key annotated ``secret`` or whose
name looks sensitive (``PASSWORD``, ``TOKEN``, ``SECRET``, ``API_KEY``...):
such values are rendered as :data:`MASK`.  Undocumented findings never show
values at all, and ``user:password@`` credentials embedded in other values
are masked too.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Mapping
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "SUPPORTED_TYPES",
    "ContractReport",
    "EnvVarSpec",
    "Finding",
    "check_env_contract",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
]

MASK = "****"
SUPPORTED_TYPES = ("str", "int", "bool", "url", "secret")

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z_]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_SENSITIVE_RE = re.compile(
    r"SECRET|PASSWORD|PASSWD|PWD|TOKEN|CREDENTIAL|PRIVATE_?KEY|API_?KEY"
    r"|ACCESS_?KEY|AUTH|SIGNING_?KEY|ENCRYPTION_?KEY",
    re.IGNORECASE,
)
_USERINFO_RE = re.compile(r"([^:/@\s]+):[^@/\s]*@")
_INT_RE = re.compile(r"[+-]?\d+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n", "t": "\t"}
_KIND_ORDER = {"missing": 0, "undocumented": 1, "type_mismatch": 2}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented variable from a ``.env.example`` file."""

    name: str
    example: str
    type: str = "str"
    required: bool = True
    line: int = 0

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class Finding:
    """A single contract violation; ``message`` is already masked."""

    kind: str
    key: str
    message: str


@dataclass(frozen=True)
class ContractReport:
    findings: tuple[Finding, ...]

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
    """Return whether a variable name suggests its value is a secret."""
    return bool(_SENSITIVE_RE.search(name))


def mask_value(name: str, value: str, *, secret: bool = False) -> str:
    """Return ``value`` as safe to display for variable ``name``."""
    if secret or is_sensitive_name(name):
        return MASK
    return _mask_url_password(value)


def _mask_url_password(value: str) -> str:
    return _USERINFO_RE.sub(rf"\1:{MASK}@", value)


def _parse_value(raw: str, lineno: int) -> tuple[str, str]:
    """Split ``raw`` (text after ``=``) into ``(value, inline_comment)``."""
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        quote = raw[0]
        chars: list[str] = []
        i = 1
        while i < len(raw):
            ch = raw[i]
            if ch == quote:
                break
            if quote == '"' and ch == "\\" and i + 1 < len(raw):
                nxt = raw[i + 1]
                chars.append(_ESCAPES.get(nxt, "\\" + nxt))
                i += 2
                continue
            chars.append(ch)
            i += 1
        else:
            raise ValueError(f"line {lineno}: unterminated {quote} quote")
        rest = raw[i + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise ValueError(f"line {lineno}: unexpected text after quoted value")
        return "".join(chars), rest[1:]
    if raw.startswith("#"):
        return "", raw[1:]
    match = re.search(r"\s#", raw)
    if match is None:
        return raw, ""
    return raw[: match.start()].rstrip(), raw[match.end() :]


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order."""
    specs: dict[str, EnvVarSpec] = {}
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[len("export ") :].lstrip()
        key, sep, raw = stripped.partition("=")
        key = key.strip()
        if not sep or not _KEY_RE.fullmatch(key):
            raise ValueError(f"line {lineno}: expected KEY=VALUE")
        if key in specs:
            raise ValueError(f"line {lineno}: duplicate key {key}")
        value, comment = _parse_value(raw, lineno)
        type_match = _TYPE_RE.search(comment)
        var_type = type_match.group(1).lower() if type_match else "str"
        if var_type not in SUPPORTED_TYPES:
            raise ValueError(f"line {lineno}: unsupported type {var_type!r} for {key}")
        specs[key] = EnvVarSpec(
            name=key,
            example=value,
            type=var_type,
            required=not _OPTIONAL_RE.search(comment),
            line=lineno,
        )
    return specs


def _matches_type(var_type: str, value: str) -> bool:
    if var_type == "int":
        return bool(_INT_RE.fullmatch(value.strip()))
    if var_type == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if var_type == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return False
        return parts.scheme.isalpha() and bool(parts.netloc)
    if var_type == "secret":
        return value != ""
    return True


def check_env_contract(
    specs: Mapping[str, EnvVarSpec],
    candidate: Mapping[str, str],
    *,
    allow_undocumented: bool = False,
) -> ContractReport:
    """Validate ``candidate`` against ``specs``; diagnostics are masked."""
    findings: list[Finding] = []
    for name, spec in specs.items():
        if name not in candidate:
            if spec.required:
                findings.append(
                    Finding("missing", name, f"{name}: required key is missing")
                )
            continue
        value = candidate[name]
        if not _matches_type(spec.type, value):
            shown = mask_value(name, value, secret=spec.sensitive)
            findings.append(
                Finding(
                    "type_mismatch",
                    name,
                    f"{name}: expected {spec.type}, got {shown!r}",
                )
            )
    if not allow_undocumented:
        for name in candidate:
            if name not in specs:
                findings.append(
                    Finding(
                        "undocumented",
                        name,
                        f"{name}: key is not documented in .env.example",
                    )
                )
    findings.sort(key=lambda f: (_KIND_ORDER[f.kind], f.key))
    return ContractReport(tuple(findings))
