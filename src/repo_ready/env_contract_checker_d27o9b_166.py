"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into an ordered mapping of :class:`EnvSpec`,
and :func:`check_env_contract` validates a candidate mapping (for example
``os.environ``) against it, returning a sorted list of :class:`EnvFinding`:

- ``missing``: a required key is absent from the candidate;
- ``extra``: the candidate holds a key the contract does not document;
- ``type_mismatch``: a value does not match the key's annotated type.

The ``.env.example`` format
---------------------------
One ``KEY=VALUE`` assignment per line, optionally prefixed with ``export``.
Blank lines and lines starting with ``#`` are ignored.  Values may be bare,
``"double-quoted"`` (backslash escapes ``\\"``, ``\\\\`` and ``\\n``) or
``'single-quoted'`` (taken literally).  Text after a quoted value, or after
whitespace followed by ``#`` in a bare value, is an inline comment.  An inline
comment may carry a type annotation, ``# type: int``, with one of ``str``,
``int``, ``bool``, ``url`` or ``secret`` (the default is ``str``), and the word
``optional`` to mark the key as not required.  Every other key is required.

Masking
-------
Values of keys annotated ``secret`` or whose name looks sensitive (contains a
part such as ``PASSWORD``, ``TOKEN``, ``SECRET`` or ``KEY``) are replaced by
:data:`MASK` in every finding message and in :func:`format_findings` output.
Parse errors report only the line number, never the line text.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

MASK = "******"
TYPES = ("str", "int", "bool", "url", "secret")
SENSITIVE_NAME_PARTS = frozenset(
    {
        "APIKEY",
        "AUTH",
        "CREDENTIAL",
        "CREDENTIALS",
        "DSN",
        "KEY",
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

_ASSIGNMENT = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z]+)")
_OPTIONAL = re.compile(r"\boptional\b", re.IGNORECASE)
_INT = re.compile(r"^[+-]?\d+$")
_BOOLS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n"}


@dataclass(frozen=True)
class EnvSpec:
    """One documented key of a ``.env.example`` file."""

    name: str
    type: str = "str"
    required: bool = True
    example: str = ""
    line: int = 0

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvFinding:
    """A contract violation; ``message`` never holds a raw sensitive value."""

    code: str
    key: str
    message: str


def is_sensitive_name(name: str) -> bool:
    """Return whether a variable name looks like it holds a secret."""
    parts = re.split(r"[^A-Za-z0-9]+", name.upper())
    return any(part in SENSITIVE_NAME_PARTS for part in parts)


def mask_value(value: str, sensitive: bool) -> str:
    """Return ``value`` quoted for display, or :data:`MASK` when sensitive."""
    return MASK if sensitive else repr(value)


def _split_value(raw: str, line_no: int) -> tuple[str, str]:
    """Split the right-hand side of an assignment into value and comment."""
    if raw[:1] in ('"', "'"):
        quote = raw[0]
        chars: list[str] = []
        index = 1
        while index < len(raw):
            char = raw[index]
            if char == quote:
                break
            if quote == '"' and char == "\\" and index + 1 < len(raw):
                index += 1
                char = _ESCAPES.get(raw[index], "\\" + raw[index])
            chars.append(char)
            index += 1
        else:
            raise ValueError(f"line {line_no}: unterminated quoted value")
        rest = raw[index + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise ValueError(f"line {line_no}: unexpected text after quoted value")
        return "".join(chars), rest[1:]
    match = re.search(r"(?:^|\s)#", raw)
    if match is None:
        return raw.strip(), ""
    return raw[: match.start()].strip(), raw[match.end() :]


def parse_env_example(text: str) -> dict[str, EnvSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order.

    Raises :class:`ValueError` for malformed lines, unknown types and
    duplicate keys.
    """
    specs: dict[str, EnvSpec] = {}
    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _ASSIGNMENT.match(stripped)
        if match is None:
            raise ValueError(f"line {line_no}: expected KEY=VALUE")
        name, raw = match.groups()
        if name in specs:
            raise ValueError(f"line {line_no}: duplicate key {name}")
        value, comment = _split_value(raw, line_no)
        type_match = _TYPE_ANNOTATION.search(comment)
        type_name = type_match.group(1).lower() if type_match else "str"
        if type_name not in TYPES:
            raise ValueError(f"line {line_no}: unknown type {type_name!r} for {name}")
        specs[name] = EnvSpec(
            name=name,
            type=type_name,
            required=_OPTIONAL.search(comment) is None,
            example=value,
            line=line_no,
        )
    return specs


def _is_url(value: str) -> bool:
    parts = urlsplit(value)
    return bool(re.fullmatch(r"[A-Za-z][A-Za-z0-9+.-]*", parts.scheme)) and bool(
        parts.netloc
    )


def value_matches_type(value: str, type_name: str) -> bool:
    """Return whether ``value`` is valid for the annotated ``type_name``."""
    if type_name == "int":
        return bool(_INT.match(value.strip()))
    if type_name == "bool":
        return value.strip().lower() in _BOOLS
    if type_name == "url":
        return _is_url(value.strip())
    if type_name == "secret":
        return value != ""
    return True


def check_env_contract(
    specs: Mapping[str, EnvSpec], env: Mapping[str, str]
) -> list[EnvFinding]:
    """Validate ``env`` against ``specs``; findings are sorted by key and code."""
    findings: list[EnvFinding] = []
    for name, spec in specs.items():
        if name not in env:
            if spec.required:
                findings.append(
                    EnvFinding("missing", name, f"{name}: required key is missing")
                )
            continue
        value = env[name]
        if not value_matches_type(value, spec.type):
            shown = mask_value(value, spec.sensitive)
            findings.append(
                EnvFinding(
                    "type_mismatch",
                    name,
                    f"{name}: expected {spec.type}, got {shown}",
                )
            )
    for name in env:
        if name not in specs:
            shown = mask_value(env[name], is_sensitive_name(name))
            findings.append(
                EnvFinding("extra", name, f"{name}: undocumented key (value {shown})")
            )
    return sorted(findings, key=lambda finding: (finding.key, finding.code))


def format_findings(findings: list[EnvFinding]) -> str:
    """Render findings one per line as ``code: message``."""
    if not findings:
        return "environment matches contract"
    return "\n".join(f"{finding.code}: {finding.message}" for finding in findings)
