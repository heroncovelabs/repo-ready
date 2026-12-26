"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into an ordered mapping of :class:`EnvSpec`;
:func:`check_env_contract` compares a candidate mapping (for example
``dict(os.environ)``) with those specs and returns a sorted list of
:class:`EnvFinding`; :func:`format_findings` renders them as text.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Each other line is ``KEY=value``, optionally prefixed with ``export``.  Keys
  match ``[A-Za-z_][A-Za-z0-9_]*`` and must be unique.
- Values may be unquoted, ``'single quoted'`` (taken literally) or
  ``"double quoted"`` (``\\"``, ``\\\\``, ``\\n`` and ``\\t`` are unescaped).
  A ``#`` inside quotes is part of the value; in an unquoted value an inline
  comment starts at a ``#`` preceded by whitespace.
- An inline comment may carry an annotation ``# type: int|bool|url|secret``
  (case-insensitive).  Keys without one are plain strings.  The word
  ``optional`` anywhere in the inline comment marks the key as not required;
  every other key is required.

Malformed lines, duplicate keys and unknown types raise :class:`ValueError`
naming the line number.

Findings
--------
- ``missing``: a required key is absent from the candidate mapping;
- ``extra``: the candidate defines a key the example does not document;
- ``type_mismatch``: a present value does not match its annotated type.  Ints
  are optionally signed decimal digits; bools are one of ``true/false``,
  ``1/0``, ``yes/no``, ``on/off`` (case-insensitive); urls need a scheme and a
  host; secrets must be non-empty.

Masking
-------
A value is shown as ``***`` in every finding when its key is annotated
``secret`` or its name looks sensitive (a ``_``-separated part such as
``SECRET``, ``TOKEN``, ``PASSWORD`` or ``KEY``).  Raw values of such keys never
appear in findings, messages, reprs or formatted reports.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Mapping
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "SUPPORTED_TYPES",
    "EnvFinding",
    "EnvSpec",
    "check_env_contract",
    "format_findings",
    "is_sensitive_name",
    "parse_env_example",
]

MASK = "***"
SUPPORTED_TYPES = frozenset({"str", "int", "bool", "url", "secret"})

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z]+)", re.IGNORECASE)
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?[0-9]+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_DOUBLE_QUOTE_ESCAPES = {'"': '"', "\\": "\\", "n": "\n", "t": "\t"}
_SENSITIVE_PARTS = frozenset(
    {
        "AUTH",
        "APIKEY",
        "COOKIE",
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
        "SESSION",
        "TOKEN",
    }
)
_KIND_ORDER = {"missing": 0, "extra": 1, "type_mismatch": 2}


@dataclass(frozen=True)
class EnvSpec:
    """One documented key of a ``.env.example`` file."""

    name: str
    type: str = "str"
    required: bool = True
    example: str = field(default="", repr=False)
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
    """Return whether a variable name looks like it holds a secret."""
    return any(part in _SENSITIVE_PARTS for part in name.upper().split("_"))


def parse_env_example(text: str) -> dict[str, EnvSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order."""
    specs: dict[str, EnvSpec] = {}
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export ") or line.startswith("export\t"):
            line = line[len("export") :].lstrip()
        name, sep, rest = line.partition("=")
        name = name.strip()
        if not sep or not _KEY_RE.fullmatch(name):
            raise ValueError(f"line {lineno}: expected KEY=value, got {raw.strip()!r}")
        if name in specs:
            raise ValueError(f"line {lineno}: duplicate key {name!r}")
        example, comment = _split_value(rest, lineno)
        specs[name] = EnvSpec(
            name=name,
            type=_parse_type(comment, lineno),
            required=not _OPTIONAL_RE.search(comment),
            example=example,
            line=lineno,
        )
    return specs


def check_env_contract(
    specs: Mapping[str, EnvSpec], env: Mapping[str, str]
) -> list[EnvFinding]:
    """Compare ``env`` with ``specs``; findings are sorted by key, then kind."""
    findings: list[EnvFinding] = []
    for name, spec in specs.items():
        if name not in env:
            if spec.required:
                findings.append(
                    EnvFinding("missing", name, f"{name}: required key is missing")
                )
            continue
        value = env[name]
        if not _matches_type(value, spec.type):
            shown = _display(value, spec.sensitive)
            findings.append(
                EnvFinding(
                    "type_mismatch",
                    name,
                    f"{name}: expected {spec.type}, got {shown!r}",
                    shown,
                )
            )
    for name in env:
        if name not in specs:
            shown = _display(env[name], is_sensitive_name(name))
            findings.append(
                EnvFinding(
                    "extra",
                    name,
                    f"{name}: undocumented key (value {shown!r})",
                    shown,
                )
            )
    findings.sort(key=lambda f: (f.key, _KIND_ORDER[f.kind]))
    return findings


def format_findings(findings: Iterable[EnvFinding]) -> str:
    """Render findings one per line, or a success line when there are none."""
    lines = [f"[{f.kind}] {f.message}" for f in findings]
    return "\n".join(lines) if lines else "env contract OK"


def _split_value(rest: str, lineno: int) -> tuple[str, str]:
    """Split the right-hand side of ``=`` into (value, inline comment)."""
    if rest.lstrip()[:1] in ("'", '"'):
        rest = rest.lstrip()
        quote = rest[0]
        chars: list[str] = []
        i = 1
        while i < len(rest):
            char = rest[i]
            if quote == '"' and char == "\\" and i + 1 < len(rest):
                nxt = rest[i + 1]
                chars.append(_DOUBLE_QUOTE_ESCAPES.get(nxt, "\\" + nxt))
                i += 2
                continue
            if char == quote:
                break
            chars.append(char)
            i += 1
        else:
            raise ValueError(f"line {lineno}: unterminated {quote} quote")
        tail = rest[i + 1 :].strip()
        if tail and not tail.startswith("#"):
            raise ValueError(f"line {lineno}: unexpected text after quoted value")
        return "".join(chars), tail[1:].strip()
    match = re.search(r"\s#", rest)
    if match is None:
        return rest.strip(), ""
    return rest[: match.start()].strip(), rest[match.end() :].strip()


def _parse_type(comment: str, lineno: int) -> str:
    match = _TYPE_RE.search(comment)
    if match is None:
        return "str"
    type_name = match.group(1).lower()
    if type_name not in SUPPORTED_TYPES:
        raise ValueError(f"line {lineno}: unknown type {match.group(1)!r}")
    return type_name


def _matches_type(value: str, type_name: str) -> bool:
    if type_name == "int":
        return _INT_RE.fullmatch(value.strip()) is not None
    if type_name == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if type_name == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return False
        return bool(parts.scheme) and bool(parts.netloc)
    if type_name == "secret":
        return value != ""
    return True


def _display(value: str, sensitive: bool) -> str:
    return MASK if sensitive else value
