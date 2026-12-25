"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic: the same inputs always produce the
same, sorted findings.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Entries are ``KEY=VALUE`` with an optional ``export`` prefix.  Keys must match
  ``[A-Za-z_][A-Za-z0-9_]*`` and may appear only once.
- Values may be unquoted, ``'single quoted'`` (taken literally) or
  ``"double quoted"`` (``\\n``, ``\\t``, ``\\"`` and ``\\\\`` escapes).  An
  unquoted value ends at the first ``#`` preceded by whitespace.
- An inline comment may carry a type annotation, ``# type: int``, where the
  type is one of ``str`` (the default), ``int``, ``bool``, ``url`` or
  ``secret``.  The word ``optional`` anywhere in the inline comment marks the
  key as optional; every other key is required.

Validation
----------
:func:`check_env_contract` reports ``missing_key`` (a required key is absent),
``extra_key`` (a key the contract does not document) and ``type_mismatch`` (a
value that does not parse as the annotated type).

Masking
-------
Values of ``secret``-typed keys and of keys whose name looks sensitive (a
``_``-separated part such as ``PASSWORD``, ``TOKEN`` or ``KEY``) are replaced by
:data:`MASK` in every diagnostic.  Findings never hold raw values: they hold
only the already-masked display text.  Credentials embedded in URLs
(``scheme://user:password@host``) are masked as well.  Parse errors cite line
numbers and keys, never values.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Tuple, Union
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "SUPPORTED_TYPES",
    "EnvContractFinding",
    "EnvContractReport",
    "EnvVarSpec",
    "check_env_contract",
    "display_value",
    "is_sensitive_name",
    "parse_env_example",
    "parse_env_example_file",
]

MASK = "****"
SUPPORTED_TYPES = ("str", "int", "bool", "url", "secret")

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?\d+\Z")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_PARTS = frozenset(
    {
        "APIKEY",
        "AUTH",
        "CREDENTIAL",
        "CREDENTIALS",
        "KEY",
        "PASS",
        "PASSWD",
        "PASSWORD",
        "PRIVATE",
        "PWD",
        "SALT",
        "SECRET",
        "SECRETS",
        "SESSION",
        "SIGNATURE",
        "TOKEN",
    }
)
_DOUBLE_QUOTE_ESCAPES = {"n": "\n", "t": "\t", "r": "\r", '"': '"', "\\": "\\"}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key from a ``.env.example`` file."""

    name: str
    example: str
    type: str = "str"
    required: bool = True
    line: int = 0

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvContractFinding:
    """A contract violation; ``value`` is display text, already masked."""

    code: str
    key: str
    message: str
    value: Optional[str] = None

    def to_dict(self) -> Dict[str, Optional[str]]:
        return {"code": self.code, "key": self.key, "message": self.message, "value": self.value}


@dataclass(frozen=True)
class EnvContractReport:
    findings: Tuple[EnvContractFinding, ...]

    @property
    def ok(self) -> bool:
        return not self.findings

    def to_dict(self) -> Dict[str, object]:
        return {"ok": self.ok, "findings": [finding.to_dict() for finding in self.findings]}

    def render(self) -> str:
        if self.ok:
            return "env contract: OK"
        lines = [f"env contract: {len(self.findings)} problem(s)"]
        lines.extend(f"- [{f.code}] {f.key}: {f.message}" for f in self.findings)
        return "\n".join(lines)


def is_sensitive_name(name: str) -> bool:
    """Return True when a ``_``-separated part of ``name`` looks sensitive."""
    return any(part in _SENSITIVE_PARTS for part in name.upper().split("_"))


def display_value(value: str, sensitive: bool) -> str:
    """Return ``value`` as safe diagnostic text."""
    if sensitive:
        return MASK
    return repr(_mask_url_password(value))


def _mask_url_password(value: str) -> str:
    try:
        parts = urlsplit(value)
    except ValueError:
        return value
    if parts.password is None:
        return value
    userinfo, _, host = parts.netloc.rpartition("@")
    user = userinfo.split(":", 1)[0]
    return parts._replace(netloc=f"{user}:{MASK}@{host}").geturl()


def _parse_quoted(text: str, line_no: int, key: str) -> Tuple[str, str]:
    """Split a quoted value from the rest of the line."""
    quote = text[0]
    chars: List[str] = []
    index = 1
    while index < len(text):
        char = text[index]
        if char == quote:
            return "".join(chars), text[index + 1 :]
        if quote == '"' and char == "\\" and index + 1 < len(text):
            following = text[index + 1]
            chars.append(_DOUBLE_QUOTE_ESCAPES.get(following, "\\" + following))
            index += 2
            continue
        chars.append(char)
        index += 1
    raise ValueError(f"line {line_no}: unterminated quoted value for {key}")


def _split_value(text: str, line_no: int, key: str) -> Tuple[str, str]:
    """Return ``(value, inline_comment)`` for the text after ``=``."""
    text = text.strip()
    if text[:1] in ("'", '"'):
        value, rest = _parse_quoted(text, line_no, key)
        rest = rest.strip()
        if rest and not rest.startswith("#"):
            raise ValueError(f"line {line_no}: unexpected text after quoted value for {key}")
        return value, rest[1:]
    if text.startswith("#"):
        return "", text[1:]
    match = re.search(r"\s#", text)
    if match is None:
        return text, ""
    return text[: match.start()].rstrip(), text[match.end() :]


def parse_env_example(text: str) -> Dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order."""
    specs: Dict[str, EnvVarSpec] = {}
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, sep, rest = line.partition("=")
        key = key.strip()
        if not sep or not _KEY_RE.match(key):
            raise ValueError(f"line {line_no}: expected KEY=VALUE")
        if key in specs:
            raise ValueError(f"line {line_no}: duplicate key {key}")
        value, comment = _split_value(rest, line_no, key)
        type_match = _TYPE_RE.search(comment)
        var_type = type_match.group(1).lower() if type_match else "str"
        if var_type not in SUPPORTED_TYPES:
            raise ValueError(f"line {line_no}: unsupported type {var_type!r} for {key}")
        specs[key] = EnvVarSpec(
            name=key,
            example=value,
            type=var_type,
            required=_OPTIONAL_RE.search(comment) is None,
            line=line_no,
        )
    return specs


def parse_env_example_file(path: Union[str, Path]) -> Dict[str, EnvVarSpec]:
    return parse_env_example(Path(path).read_text(encoding="utf-8"))


def _type_error(var_type: str, value: str) -> Optional[str]:
    """Return why ``value`` is not a valid ``var_type``, or None when it is."""
    if var_type == "int" and not _INT_RE.match(value.strip()):
        return "expected int"
    if var_type == "bool" and value.strip().lower() not in _BOOL_VALUES:
        return "expected bool (true/false/1/0/yes/no/on/off)"
    if var_type == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return "expected url"
        if not parts.scheme or not parts.netloc:
            return "expected url with scheme and host"
    if var_type == "secret" and not value:
        return "expected non-empty secret"
    return None


def check_env_contract(
    specs: Mapping[str, EnvVarSpec],
    candidate: Mapping[str, str],
    *,
    allow_extra: bool = False,
) -> EnvContractReport:
    """Validate ``candidate`` (e.g. ``dict(os.environ)``) against ``specs``."""
    findings: List[EnvContractFinding] = []
    for name, spec in specs.items():
        if name not in candidate:
            if spec.required:
                findings.append(EnvContractFinding("missing_key", name, "required key is not set"))
            continue
        value = candidate[name]
        reason = _type_error(spec.type, value)
        if reason is not None:
            shown = display_value(value, spec.sensitive)
            findings.append(
                EnvContractFinding("type_mismatch", name, f"{reason}, got {shown}", shown)
            )
    if not allow_extra:
        for name in candidate:
            if name not in specs:
                shown = display_value(candidate[name], is_sensitive_name(name))
                findings.append(
                    EnvContractFinding(
                        "extra_key", name, f"key is not documented in .env.example (value {shown})", shown
                    )
                )
    findings.sort(key=lambda finding: (finding.key, finding.code))
    return EnvContractReport(tuple(findings))
