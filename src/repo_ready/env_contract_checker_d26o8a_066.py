"""Check a runtime environment against the contract documented in ``.env.example``.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into an ordered mapping of :class:`EnvVarSpec`;
:func:`check_env_contract` compares a candidate mapping (``os.environ`` by
default) with those specs and returns an :class:`EnvContractReport` whose
findings are sorted by key and kind:

- ``missing``: a required key is absent or set to an empty string;
- ``extra``: the candidate sets a key the example does not document;
- ``type_mismatch``: a value does not match the key's annotated type.

The ``.env.example`` format
---------------------------
One ``KEY=value`` assignment per line, optionally prefixed with ``export``.
Blank lines and lines starting with ``#`` are ignored.  Values may be bare,
``'single quoted'`` (taken literally) or ``"double quoted"`` (``\\n``, ``\\t``,
``\\"`` and ``\\\\`` escapes are decoded).  A ``#`` after a quoted value, or
after whitespace in a bare value, starts an inline comment.  Inside that
comment ``type: int|bool|url|secret|str`` annotates the key's type (``str``
when omitted) and the word ``optional`` marks the key as not required::

    PORT=8000              # type: int
    DEBUG=false            # type: bool, optional
    DATABASE_URL="postgres://localhost/app"  # type: url
    API_TOKEN=             # type: secret

Malformed lines, invalid key names, duplicate keys, unterminated quotes and
unknown types raise :class:`EnvExampleParseError` with the line number.

Masking
-------
Diagnostics never contain the raw value of a key annotated ``secret`` or whose
name looks sensitive (name parts such as ``PASSWORD``, ``TOKEN``, ``SECRET``
or ``KEY``); such values are rendered as :data:`MASK`.  Values of
undocumented keys are never rendered at all.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Dict, Mapping, Optional, Tuple
from urllib.parse import urlsplit

MASK = "****"
TYPES = ("str", "int", "bool", "url", "secret")

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?\d+\Z")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_ESCAPES = {"n": "\n", "t": "\t", "r": "\r", '"': '"', "\\": "\\"}
_SENSITIVE_PARTS = frozenset(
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
        "SALT",
        "SECRET",
        "TOKEN",
    }
)


class EnvExampleParseError(ValueError):
    """Raised when ``.env.example`` text cannot be parsed."""

    def __init__(self, lineno: int, reason: str) -> None:
        super().__init__(f"line {lineno}: {reason}")
        self.lineno = lineno
        self.reason = reason


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key; ``default`` is kept out of ``repr`` to avoid leaks."""

    name: str
    type: str = "str"
    required: bool = True
    default: str = field(default="", repr=False)
    lineno: int = 0

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True, order=True)
class EnvContractFinding:
    key: str
    kind: str
    message: str

    def __str__(self) -> str:
        return f"{self.kind}: {self.message}"


@dataclass(frozen=True)
class EnvContractReport:
    findings: Tuple[EnvContractFinding, ...]

    @property
    def ok(self) -> bool:
        return not self.findings

    def render(self) -> str:
        if self.ok:
            return "env contract: ok"
        lines = [f"env contract: {len(self.findings)} problem(s)"]
        lines.extend(f"- {finding}" for finding in self.findings)
        return "\n".join(lines)


def is_sensitive_name(name: str) -> bool:
    """Return whether a key name looks like it holds a credential."""
    return any(part in _SENSITIVE_PARTS for part in name.upper().split("_"))


def mask_value(spec: EnvVarSpec, value: str) -> str:
    """Return ``value`` quoted for diagnostics, or :data:`MASK` if sensitive."""
    return MASK if spec.sensitive else repr(value)


def parse_env_example(text: str) -> Dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order."""
    specs: Dict[str, EnvVarSpec] = {}
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, sep, rest = line.partition("=")
        key = key.strip()
        if not sep:
            raise EnvExampleParseError(lineno, "expected KEY=value")
        if not _KEY_RE.match(key):
            raise EnvExampleParseError(lineno, f"invalid key name {key!r}")
        if key in specs:
            raise EnvExampleParseError(lineno, f"duplicate key {key}")
        value, comment = _split_value(rest.strip(), lineno)
        var_type, required = _parse_annotation(comment, lineno)
        specs[key] = EnvVarSpec(key, var_type, required, value, lineno)
    return specs


def check_env_contract(
    specs: Mapping[str, EnvVarSpec],
    candidate: Optional[Mapping[str, str]] = None,
    *,
    allow_extra: bool = False,
) -> EnvContractReport:
    """Validate ``candidate`` (default ``os.environ``) against ``specs``."""
    env = os.environ if candidate is None else candidate
    findings = []
    for name, spec in specs.items():
        value = env.get(name, "")
        if not isinstance(value, str):
            raise TypeError(f"value of {name} must be a string")
        if value == "":
            if spec.required:
                findings.append(
                    EnvContractFinding(name, "missing", f"{name} is required but not set")
                )
            continue
        if not _matches_type(spec.type, value):
            shown = mask_value(spec, value)
            findings.append(
                EnvContractFinding(
                    name, "type_mismatch", f"{name} expected {spec.type}, got {shown}"
                )
            )
    if not allow_extra:
        for name in env:
            if name not in specs:
                findings.append(
                    EnvContractFinding(
                        name, "extra", f"{name} is not documented in .env.example"
                    )
                )
    return EnvContractReport(tuple(sorted(findings)))


def _split_value(rest: str, lineno: int) -> Tuple[str, str]:
    """Split the text after ``=`` into the value and its inline comment."""
    if rest[:1] in ("'", '"'):
        quote = rest[0]
        chars = []
        index = 1
        while index < len(rest):
            char = rest[index]
            if char == quote:
                break
            if quote == '"' and char == "\\" and index + 1 < len(rest):
                nxt = rest[index + 1]
                chars.append(_ESCAPES.get(nxt, "\\" + nxt))
                index += 2
                continue
            chars.append(char)
            index += 1
        else:
            raise EnvExampleParseError(lineno, "unterminated quoted value")
        trailing = rest[index + 1 :].strip()
        if trailing and not trailing.startswith("#"):
            raise EnvExampleParseError(lineno, "unexpected text after quoted value")
        return "".join(chars), trailing[1:]
    match = re.search(r"(?:^|\s)#", rest)
    if match is None:
        return rest, ""
    return rest[: match.start()].rstrip(), rest[match.end() :]


def _parse_annotation(comment: str, lineno: int) -> Tuple[str, bool]:
    match = _TYPE_RE.search(comment)
    var_type = match.group(1).lower() if match else "str"
    if var_type not in TYPES:
        raise EnvExampleParseError(lineno, f"unknown type {var_type!r}")
    return var_type, not _OPTIONAL_RE.search(comment)


def _matches_type(var_type: str, value: str) -> bool:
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
    return True
