"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic: :func:`parse_env_example` turns the
text of a ``.env.example`` file into :class:`EnvVarSpec` entries, and
:func:`check_env_contract` compares a candidate mapping (for example
``os.environ``) with them, returning findings sorted by key and kind.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Entries are ``KEY=value`` with an optional leading ``export``.  Keys must be
  shell-style identifiers; a duplicated key raises :class:`ValueError`.
- Values may be double- or single-quoted; a ``#`` inside quotes is part of the
  value.  In unquoted values a ``#`` preceded by whitespace starts a comment.
- An inline comment may carry ``type: int|bool|url|secret|str`` (default
  ``str``) and the word ``optional``, e.g. ``PORT=8000  # type: int, optional``.
  Keys are required unless marked ``optional``.

Findings
--------
- ``missing``: a required key is absent from the candidate mapping;
- ``extra``: the candidate holds a key the example does not document;
- ``type_mismatch``: a documented key holds a value that is not a valid
  ``int``, ``bool`` (true/false/1/0/yes/no/on/off), ``url`` (scheme and host)
  or non-empty ``secret``.

Masking
-------
Values of keys annotated ``secret`` or whose name looks sensitive (contains
``SECRET``, ``PASSWORD``, ``TOKEN``, ``KEY``, ...) are rendered as
:data:`MASK` in every message, ``repr`` and report, so raw values never appear.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Mapping
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "SUPPORTED_TYPES",
    "ContractFinding",
    "EnvVarSpec",
    "check_env_contract",
    "format_findings",
    "is_sensitive_name",
    "parse_env_example",
]

MASK = "***"
SUPPORTED_TYPES = ("str", "int", "bool", "url", "secret")

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?\d+\Z")
_SENSITIVE_RE = re.compile(
    r"SECRET|PASSWORD|PASSWD|PWD|TOKEN|KEY|CREDENTIAL|PRIVATE|AUTH|SIGNATURE|SALT",
    re.IGNORECASE,
)
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented variable; ``default`` is hidden from ``repr``."""

    name: str
    type: str = "str"
    required: bool = True
    line: int = 0
    default: str = field(default="", repr=False)

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True, order=True)
class ContractFinding:
    """A single contract violation; ``message`` never holds a sensitive value."""

    key: str
    kind: str
    message: str

    def __str__(self) -> str:
        return f"{self.kind}: {self.key}: {self.message}"


def is_sensitive_name(name: str) -> bool:
    """Return whether a variable name suggests its value is a secret."""
    return bool(_SENSITIVE_RE.search(name))


def _split_value(raw: str, lineno: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, inline_comment)``."""
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        quote = raw[0]
        end = raw.find(quote, 1)
        if end == -1:
            raise ValueError(f"line {lineno}: unterminated {quote} quote")
        rest = raw[end + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise ValueError(f"line {lineno}: unexpected text after quoted value")
        return raw[1:end], rest[1:].strip()
    match = re.search(r"(^|\s)#", raw)
    if match is None:
        return raw, ""
    return raw[: match.start()].strip(), raw[match.end() :].strip()


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by variable name."""
    specs: dict[str, EnvVarSpec] = {}
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[len("export ") :].lstrip()
        name, sep, raw_value = stripped.partition("=")
        name = name.strip()
        if not sep or not _KEY_RE.match(name):
            raise ValueError(f"line {lineno}: expected KEY=value")
        if name in specs:
            raise ValueError(f"line {lineno}: duplicate key {name}")
        value, comment = _split_value(raw_value, lineno)
        type_match = _TYPE_RE.search(comment)
        var_type = type_match.group(1).lower() if type_match else "str"
        if var_type not in SUPPORTED_TYPES:
            raise ValueError(f"line {lineno}: unsupported type {var_type!r} for {name}")
        specs[name] = EnvVarSpec(
            name=name,
            type=var_type,
            required=not _OPTIONAL_RE.search(comment),
            line=lineno,
            default=value,
        )
    return specs


def _is_valid(var_type: str, value: str) -> bool:
    if var_type == "int":
        return bool(_INT_RE.match(value.strip()))
    if var_type == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if var_type == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return False
        return bool(parts.scheme and parts.netloc)
    if var_type == "secret":
        return bool(value.strip())
    return True


def check_env_contract(
    specs: Mapping[str, EnvVarSpec], env: Mapping[str, str]
) -> list[ContractFinding]:
    """Return sorted findings for ``env`` measured against ``specs``."""
    findings = []
    for name, spec in specs.items():
        if name not in env:
            if spec.required:
                findings.append(
                    ContractFinding(name, "missing", f"required {spec.type} variable is not set")
                )
            continue
        value = env[name]
        if not _is_valid(spec.type, value):
            shown = MASK if spec.sensitive else repr(value)
            findings.append(
                ContractFinding(name, "type_mismatch", f"expected {spec.type}, got {shown}")
            )
    for name in env:
        if name not in specs:
            findings.append(
                ContractFinding(name, "extra", "variable is not documented in .env.example")
            )
    return sorted(findings)


def format_findings(findings: Iterable[ContractFinding]) -> str:
    """Render findings one per line, or ``OK`` when there are none."""
    lines = [str(finding) for finding in findings]
    return "\n".join(lines) if lines else "OK"
