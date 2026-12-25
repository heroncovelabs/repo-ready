"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into an ordered mapping of :class:`EnvVarSpec`;
:func:`check_env_contract` validates a candidate mapping (for example
``os.environ``) against it and returns a sorted tuple of :class:`EnvFinding`:

- ``missing_key``: a required documented key is absent from the candidate;
- ``extra_key``: the candidate holds a key the contract does not document;
- ``type_mismatch``: a documented key's value does not match its type.

The ``.env.example`` format
---------------------------
One ``KEY=value`` assignment per line, optionally prefixed with ``export``.
Blank lines and lines starting with ``#`` are ignored.  Values may be bare,
``'single quoted'`` (taken literally) or ``"double quoted"`` (supporting the
``\\"``, ``\\\\`` and ``\\n`` escapes).  In a bare value, a ``#`` at the start
or after whitespace begins an inline comment; inside quotes it is part of the
value.  The inline comment may carry annotations:

- ``type: int|bool|url|secret`` sets the expected type (default: any string);
- the word ``optional`` marks the key as not required.

For example ``PORT=8080  # type: int`` or ``SENTRY_DSN=  # type: url, optional``.
Malformed lines, duplicate keys and unknown types raise :class:`ValueError`.
Error messages never quote a value.

Masking
-------
A value is sensitive when its key is annotated ``type: secret`` or its name
contains a sensitive word (``SECRET``, ``TOKEN``, ``PASSWORD``, ``KEY``, ...).
Sensitive values are always rendered as :data:`MASK` in findings, so neither
the raw value nor its length appears in any diagnostic output.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Mapping
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "VALID_TYPES",
    "EnvFinding",
    "EnvVarSpec",
    "check_env_contract",
    "format_findings",
    "is_sensitive_name",
    "parse_env_example",
]

MASK = "******"
VALID_TYPES = frozenset({"str", "int", "bool", "url", "secret"})

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z_]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?[0-9]+")
_URL_SCHEME_RE = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_WORDS = frozenset(
    {
        "APIKEY",
        "AUTH",
        "CREDENTIAL",
        "CREDENTIALS",
        "DSN",
        "KEY",
        "PASS",
        "PASSWD",
        "PASSWORD",
        "PRIVATE",
        "PWD",
        "SECRET",
        "TOKEN",
    }
)
_KIND_ORDER = {"missing_key": 0, "extra_key": 1, "type_mismatch": 2}
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n"}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key of a ``.env.example`` file."""

    name: str
    default: str
    type: str = "str"
    required: bool = True
    line: int = 0

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvFinding:
    """One contract violation; ``value`` is already masked when sensitive."""

    kind: str
    key: str
    message: str
    value: str | None = None


def is_sensitive_name(name: str) -> bool:
    """Return whether ``name`` contains a sensitive word such as ``TOKEN``."""
    words = [word for word in re.split(r"[^A-Z0-9]+", name.upper()) if word]
    return any(word in _SENSITIVE_WORDS for word in words)


def _parse_quoted(rest: str, line_no: int) -> tuple[str, str]:
    """Split ``rest`` (starting with a quote) into its value and the remainder."""
    quote = rest[0]
    chars: list[str] = []
    index = 1
    while index < len(rest):
        char = rest[index]
        if char == quote:
            return "".join(chars), rest[index + 1 :]
        if quote == '"' and char == "\\" and index + 1 < len(rest):
            escaped = rest[index + 1]
            chars.append(_ESCAPES.get(escaped, "\\" + escaped))
            index += 2
            continue
        chars.append(char)
        index += 1
    raise ValueError(f"line {line_no}: unterminated quoted value")


def _split_value(rest: str, line_no: int) -> tuple[str, str]:
    """Return ``(value, comment)`` for the text after ``=``."""
    rest = rest.lstrip()
    if rest[:1] in ("'", '"'):
        value, remainder = _parse_quoted(rest, line_no)
        remainder = remainder.strip()
        if remainder and not remainder.startswith("#"):
            raise ValueError(f"line {line_no}: unexpected text after quoted value")
        return value, remainder[1:]
    match = re.search(r"(?:^|\s)#", rest)
    if match is None:
        return rest.strip(), ""
    return rest[: match.start()].strip(), rest[match.end() :]


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order."""
    specs: dict[str, EnvVarSpec] = {}
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, sep, rest = line.partition("=")
        key = key.strip()
        if not sep or not _KEY_RE.fullmatch(key):
            raise ValueError(f"line {line_no}: expected KEY=value assignment")
        if key in specs:
            raise ValueError(f"line {line_no}: duplicate key {key}")
        value, comment = _split_value(rest, line_no)
        type_match = _TYPE_RE.search(comment)
        var_type = type_match.group(1).lower() if type_match else "str"
        if var_type not in VALID_TYPES:
            raise ValueError(f"line {line_no}: unknown type {var_type!r} for {key}")
        specs[key] = EnvVarSpec(
            name=key,
            default=value,
            type=var_type,
            required=_OPTIONAL_RE.search(comment) is None,
            line=line_no,
        )
    return specs


def _type_error(var_type: str, value: str) -> str | None:
    """Return why ``value`` does not match ``var_type``, or ``None`` if it does."""
    if var_type == "int" and not _INT_RE.fullmatch(value.strip()):
        return "expected an integer"
    if var_type == "bool" and value.strip().lower() not in _BOOL_VALUES:
        return "expected a boolean (true/false/1/0/yes/no/on/off)"
    if var_type == "url":
        parts = urlsplit(value.strip())
        if not _URL_SCHEME_RE.fullmatch(parts.scheme) or not parts.netloc:
            return "expected a URL with scheme and host"
    if var_type == "secret" and not value:
        return "expected a non-empty secret"
    return None


def _display(value: str, sensitive: bool) -> str:
    return MASK if sensitive else repr(value)


def check_env_contract(
    contract: str | Mapping[str, EnvVarSpec],
    candidate: Mapping[str, str],
) -> tuple[EnvFinding, ...]:
    """Validate ``candidate`` against ``contract`` (``.env.example`` text or specs).

    Findings are sorted by key, then by kind; an empty tuple means the
    candidate satisfies the contract.
    """
    specs = parse_env_example(contract) if isinstance(contract, str) else contract
    findings: list[EnvFinding] = []
    for key, value in candidate.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("candidate keys and values must be strings")
        spec = specs.get(key)
        if spec is None:
            shown = _display(value, is_sensitive_name(key))
            findings.append(
                EnvFinding("extra_key", key, f"{key}: undocumented key (value {shown})", shown)
            )
            continue
        reason = _type_error(spec.type, value)
        if reason is not None:
            shown = _display(value, spec.sensitive)
            findings.append(
                EnvFinding(
                    "type_mismatch",
                    key,
                    f"{key}: {reason}, got {shown} (type: {spec.type})",
                    shown,
                )
            )
    for key, spec in specs.items():
        if spec.required and key not in candidate:
            findings.append(EnvFinding("missing_key", key, f"{key}: required key is missing"))
    findings.sort(key=lambda finding: (finding.key, _KIND_ORDER[finding.kind]))
    return tuple(findings)


def format_findings(findings: tuple[EnvFinding, ...]) -> str:
    """Render findings as one ``kind: message`` line each (masked values only)."""
    if not findings:
        return "env contract OK"
    return "\n".join(f"{finding.kind}: {finding.message}" for finding in findings)
