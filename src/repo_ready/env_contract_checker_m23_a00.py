"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic: :func:`parse_env_example` turns the
text of a ``.env.example`` file into an ordered mapping of :class:`EnvVarSpec`,
and :func:`check_env_contract` compares a candidate mapping (for example
``os.environ``) against it, returning findings sorted by key and code:

- ``missing``: a required key that the candidate does not define;
- ``undocumented``: a candidate key that the example file does not declare;
- ``type_mismatch``: a value that does not match the declared type.

The ``.env.example`` format
---------------------------
One ``KEY=VALUE`` assignment per line, optionally prefixed with ``export``.
Blank lines and lines starting with ``#`` are ignored.  Values may be bare,
``'single quoted'`` (taken literally) or ``"double quoted"`` (``\\"``,
``\\\\`` and ``\\n`` escapes).  A ``#`` preceded by whitespace (or right after
``=``) starts an inline comment on a bare value; after a quoted value only a
comment may follow.  An inline comment may annotate the key:

- ``# type: int|bool|url|secret`` declares the value type (default ``str``);
- the word ``optional`` anywhere in the comment makes the key optional.

For example ``PORT=8080  # type: int`` or ``SENTRY_DSN=  # type: url, optional``.
Malformed lines, unknown types and duplicate keys raise :class:`ValueError`
naming the line number.

Masking
-------
Diagnostics never contain a raw value of a key annotated ``secret`` or whose
name looks sensitive (``PASSWORD``, ``TOKEN``, ``API_KEY``, ...): such values
are rendered as :data:`MASK`.  Passwords embedded in URL values are redacted
as well.  Findings only carry the rendered value, so :func:`format_report` and
``repr`` of a finding are safe to log.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit, urlunsplit

__all__ = [
    "MASK",
    "SUPPORTED_TYPES",
    "EnvContractFinding",
    "EnvVarSpec",
    "check_env_contract",
    "format_report",
    "is_sensitive_name",
    "parse_env_example",
]

MASK = "********"
SUPPORTED_TYPES = ("str", "int", "bool", "url", "secret")

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z_]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?\d+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_PARTS = frozenset(
    {
        "AUTH",
        "CREDENTIAL",
        "CREDENTIALS",
        "PASS",
        "PASSPHRASE",
        "PASSWD",
        "PASSWORD",
        "PRIVATE",
        "PWD",
        "SECRET",
        "TOKEN",
    }
)
_SENSITIVE_SUFFIXES = ("APIKEY", "API_KEY", "ACCESS_KEY", "PRIVATE_KEY", "SECRET_KEY")
_DOUBLE_QUOTE_ESCAPES = {'"': '"', "\\": "\\", "n": "\n"}


@dataclass(frozen=True)
class EnvVarSpec:
    """One key declared in a ``.env.example`` file."""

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
    """A contract violation; ``value`` is already masked for display."""

    key: str
    code: str
    message: str
    value: str | None = None


def is_sensitive_name(name: str) -> bool:
    """Return whether a variable name suggests it holds a secret."""
    upper = name.upper()
    if upper.endswith(_SENSITIVE_SUFFIXES):
        return True
    return any(part in _SENSITIVE_PARTS for part in upper.split("_"))


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order."""
    specs: dict[str, EnvVarSpec] = {}
    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        name, sep, rest = line.partition("=")
        name = name.strip()
        if not sep or not _KEY_RE.fullmatch(name):
            raise ValueError(f"line {line_no}: expected KEY=VALUE")
        if name in specs:
            raise ValueError(f"line {line_no}: duplicate key {name}")
        value, comment = _split_value(rest.lstrip(), line_no)
        var_type = "str"
        type_match = _TYPE_RE.search(comment)
        if type_match:
            var_type = type_match.group(1).lower()
            if var_type not in SUPPORTED_TYPES:
                raise ValueError(f"line {line_no}: unknown type {var_type!r} for {name}")
        specs[name] = EnvVarSpec(
            name=name,
            example=value,
            type=var_type,
            required=not _OPTIONAL_RE.search(comment),
            line=line_no,
        )
    return specs


def _split_value(rest: str, line_no: int) -> tuple[str, str]:
    """Split the text after ``=`` into the value and its inline comment."""
    if rest[:1] in ("'", '"'):
        quote = rest[0]
        chars: list[str] = []
        index = 1
        while index < len(rest):
            char = rest[index]
            if char == quote:
                break
            if quote == '"' and char == "\\" and rest[index + 1 : index + 2] in _DOUBLE_QUOTE_ESCAPES:
                chars.append(_DOUBLE_QUOTE_ESCAPES[rest[index + 1]])
                index += 2
                continue
            chars.append(char)
            index += 1
        else:
            raise ValueError(f"line {line_no}: unterminated quoted value")
        tail = rest[index + 1 :].strip()
        if tail and not tail.startswith("#"):
            raise ValueError(f"line {line_no}: unexpected text after quoted value")
        return "".join(chars), tail[1:].strip()
    if rest.startswith("#"):
        return "", rest[1:].strip()
    match = re.search(r"\s#", rest)
    if match is None:
        return rest.strip(), ""
    return rest[: match.start()].strip(), rest[match.end() :].strip()


def _matches_type(value: str, var_type: str) -> bool:
    if var_type == "int":
        return bool(_INT_RE.fullmatch(value.strip()))
    if var_type == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if var_type == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return False
        return bool(parts.scheme and parts.netloc)
    if var_type == "secret":
        return value != ""
    return True


def _display(value: str, sensitive: bool) -> str:
    """Render a value for diagnostics, masking secrets and URL passwords."""
    if sensitive:
        return MASK
    try:
        parts = urlsplit(value)
        password = parts.password
    except ValueError:
        return MASK
    if password is None:
        return repr(value)
    userinfo, _, host = parts.netloc.rpartition("@")
    user = userinfo.partition(":")[0]
    netloc = f"{user}:{MASK}@{host}"
    return repr(urlunsplit(parts._replace(netloc=netloc)))


def check_env_contract(
    specs: Mapping[str, EnvVarSpec], env: Mapping[str, str]
) -> list[EnvContractFinding]:
    """Validate ``env`` against ``specs``; findings are sorted by key and code."""
    findings: list[EnvContractFinding] = []
    for name, spec in specs.items():
        if name not in env:
            if spec.required:
                findings.append(
                    EnvContractFinding(name, "missing", f"{name}: required key is not set")
                )
            continue
        value = env[name]
        if not isinstance(value, str):
            raise TypeError(f"value for {name} must be a string")
        if not _matches_type(value, spec.type):
            shown = _display(value, spec.sensitive)
            findings.append(
                EnvContractFinding(
                    name,
                    "type_mismatch",
                    f"{name}: expected {spec.type}, got {shown}",
                    shown,
                )
            )
    for name in env:
        if name not in specs:
            value = env[name]
            if not isinstance(value, str):
                raise TypeError(f"value for {name} must be a string")
            shown = _display(value, is_sensitive_name(name))
            findings.append(
                EnvContractFinding(
                    name,
                    "undocumented",
                    f"{name}: key is not documented in .env.example (value {shown})",
                    shown,
                )
            )
    return sorted(findings, key=lambda finding: (finding.key, finding.code))


def format_report(findings: list[EnvContractFinding]) -> str:
    """Render findings as one ``[code] message`` line each."""
    if not findings:
        return "env contract OK"
    return "\n".join(f"[{finding.code}] {finding.message}" for finding in findings)
