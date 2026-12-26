"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.

The ``.env.example`` format
---------------------------
One ``KEY=value`` assignment per line, optionally prefixed with ``export``.
Blank lines and lines starting with ``#`` are ignored.  Values may be bare,
``'single quoted'`` (taken literally) or ``"double quoted"`` (supporting the
escapes ``\\"``, ``\\\\``, ``\\n`` and ``\\t``).  A ``#`` after whitespace
following a bare value, or after a closing quote, starts an inline comment.

An inline comment may carry annotations:

- ``type: <name>`` where ``<name>`` is one of ``str`` (default), ``int``,
  ``bool``, ``url`` or ``secret``;
- the word ``optional``, marking the key as not required.

For example ``PORT=8080  # type: int`` or ``SENTRY_DSN=  # type: url optional``.
Malformed lines, unknown types and duplicate keys raise :class:`ValueError`.

Validation
----------
:func:`check_environment` reports, sorted by key and then kind:

- ``missing``: a required key absent from the candidate mapping;
- ``extra``: a candidate key that the contract does not document;
- ``type_mismatch``: a value that does not parse as the declared type.

Masking
-------
A value whose key is annotated ``secret`` or whose name looks sensitive (see
:data:`SENSITIVE_NAME_PATTERN`) is rendered as :data:`MASK` in every message.
Values of undocumented keys are never rendered at all.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional
from urllib.parse import urlsplit

MASK = "'***'"
VALID_TYPES = ("str", "int", "bool", "url", "secret")
SENSITIVE_NAME_PATTERN = re.compile(
    r"SECRET|TOKEN|PASSWORD|PASSWD|PASSPHRASE|CREDENTIAL|PRIVATE|API_?KEY"
    r"|ACCESS_?KEY|AUTH|SESSION|COOKIE|SALT|SIGNATURE|DSN",
    re.IGNORECASE,
)

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_TYPE_RE = re.compile(r"\btype\s*:\s*(\w+)")
_OPTIONAL_RE = re.compile(r"\boptional\b")
_INT_RE = re.compile(r"[+-]?\d+\Z")
_SCHEME_RE = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*\Z")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n", "t": "\t"}
_KIND_ORDER = {"missing": 0, "extra": 1, "type_mismatch": 2}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented variable from a ``.env.example`` file."""

    key: str
    example: str = field(repr=False)
    type: str = "str"
    required: bool = True
    line: int = 0

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.key)


@dataclass(frozen=True)
class Diagnostic:
    """One contract violation; ``message`` never contains a raw secret."""

    kind: str
    key: str
    message: str


def is_sensitive_name(key: str) -> bool:
    """Return whether ``key`` looks like it names a secret."""
    return SENSITIVE_NAME_PATTERN.search(key) is not None


def parse_env_example(text: str) -> Dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by variable name, in file order."""
    specs: Dict[str, EnvVarSpec] = {}
    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, sep, rest = line.partition("=")
        key = key.strip()
        if not sep or not _KEY_RE.match(key):
            raise ValueError(f"line {line_no}: expected KEY=value")
        if key in specs:
            raise ValueError(f"line {line_no}: duplicate key {key}")
        value, comment = _split_value(rest.lstrip(), line_no)
        var_type = "str"
        type_match = _TYPE_RE.search(comment)
        if type_match:
            var_type = type_match.group(1).lower()
            if var_type not in VALID_TYPES:
                raise ValueError(f"line {line_no}: unknown type {type_match.group(1)!r} for {key}")
        specs[key] = EnvVarSpec(
            key=key,
            example=value,
            type=var_type,
            required=_OPTIONAL_RE.search(comment) is None,
            line=line_no,
        )
    return specs


def _split_value(rest: str, line_no: int) -> "tuple[str, str]":
    """Split the text after ``=`` into ``(value, inline comment)``."""
    if rest[:1] in ("'", '"'):
        quote = rest[0]
        chars: List[str] = []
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
            raise ValueError(f"line {line_no}: unterminated quoted value")
        trailer = rest[index + 1 :].strip()
        if trailer and not trailer.startswith("#"):
            raise ValueError(f"line {line_no}: unexpected text after quoted value")
        return "".join(chars), trailer[1:]
    if rest.startswith("#"):
        return "", rest[1:]
    match = re.search(r"\s#", rest)
    if match is None:
        return rest.strip(), ""
    return rest[: match.start()].strip(), rest[match.end() :]


def _matches_type(value: str, var_type: str) -> bool:
    if var_type == "int":
        return _INT_RE.match(value.strip()) is not None
    if var_type == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if var_type == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return False
        return bool(_SCHEME_RE.match(parts.scheme) and parts.netloc)
    if var_type == "secret":
        return value != ""
    return True


def _display(spec: EnvVarSpec, value: str) -> str:
    return MASK if spec.sensitive else repr(value)


def check_environment(
    specs: Mapping[str, EnvVarSpec], env: Mapping[str, str]
) -> List[Diagnostic]:
    """Validate ``env`` against ``specs`` and return sorted diagnostics."""
    diagnostics: List[Diagnostic] = []
    for key, spec in specs.items():
        value: Optional[str] = env.get(key)
        if value is None:
            if spec.required:
                diagnostics.append(
                    Diagnostic("missing", key, f"{key}: required key is missing")
                )
        elif not _matches_type(value, spec.type):
            diagnostics.append(
                Diagnostic(
                    "type_mismatch",
                    key,
                    f"{key}: expected {spec.type}, got {_display(spec, value)}",
                )
            )
    for key in env:
        if key not in specs:
            diagnostics.append(
                Diagnostic("extra", key, f"{key}: undocumented key (value hidden)")
            )
    diagnostics.sort(key=lambda d: (d.key, _KIND_ORDER[d.kind]))
    return diagnostics


def check_env_contract(example_text: str, env: Mapping[str, str]) -> List[Diagnostic]:
    """Parse ``example_text`` and validate ``env`` against it."""
    return check_environment(parse_env_example(example_text), env)


def format_diagnostics(diagnostics: List[Diagnostic]) -> str:
    """Render diagnostics as one ``[kind] message`` line each."""
    return "\n".join(f"[{d.kind}] {d.message}" for d in diagnostics)
