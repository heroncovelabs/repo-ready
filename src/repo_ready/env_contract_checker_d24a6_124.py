"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into an ordered mapping of :class:`EnvVarSpec`,
and :func:`check_env_contract` compares a candidate mapping (for example
``os.environ``) with it, returning a sorted list of :class:`Diagnostic`:

- ``missing``: a required key is absent from the candidate;
- ``extra``: the candidate holds a key the contract does not document;
- ``type_mismatch``: a value does not match the key's annotated type.

The ``.env.example`` format
---------------------------
One ``KEY=VALUE`` assignment per line, optionally prefixed with ``export``.
Blank lines and lines starting with ``#`` are ignored.  Values may be bare,
``'single quoted'`` (taken literally) or ``"double quoted"`` (supporting the
``\\"``, ``\\\\`` and ``\\n`` escapes); a ``#`` inside quotes is part of the
value.  A trailing comment (``#`` preceded by whitespace, or after the closing
quote) may carry annotations:

- ``type: int|bool|url|secret|str`` sets the value type (default ``str``);
- ``optional`` marks the key as not required (keys are required by default).

For example ``PORT=8080  # type: int`` or ``SENTRY_DSN=  # type: url, optional``.
Malformed lines, duplicate keys and unknown types raise :class:`ValueError`
naming the offending line.

Masking
-------
Diagnostics never contain the raw value of a key annotated ``type: secret`` or
whose name looks sensitive (it contains a token such as ``PASSWORD``,
``TOKEN``, ``SECRET`` or ``KEY``); such values are rendered as ``'****'``.
Only ``type_mismatch`` diagnostics mention a value at all.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Mapping, Tuple
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "SUPPORTED_TYPES",
    "Diagnostic",
    "EnvVarSpec",
    "check_env_contract",
    "format_report",
    "is_sensitive_name",
    "parse_env_example",
]

MASK = "****"
SUPPORTED_TYPES = ("str", "int", "bool", "url", "secret")

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?[0-9]+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_TOKENS = frozenset(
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
_DOUBLE_QUOTE_ESCAPES = {'"': '"', "\\": "\\", "n": "\n"}
_CODE_ORDER = {"missing": 0, "extra": 1, "type_mismatch": 2}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented variable from a ``.env.example`` file."""

    name: str
    type: str = "str"
    required: bool = True
    example: str = ""
    line: int = 0

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class Diagnostic:
    """A single contract violation; ``message`` is already masked."""

    code: str
    key: str
    message: str

    def __str__(self) -> str:
        return f"{self.code}: {self.key}: {self.message}"


def is_sensitive_name(name: str) -> bool:
    """Return whether ``name`` contains a sensitive token such as ``TOKEN``."""
    return any(token in _SENSITIVE_TOKENS for token in name.upper().split("_"))


def parse_env_example(text: str) -> Dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order."""
    specs: Dict[str, EnvVarSpec] = {}
    for lineno, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[len("export ") :].lstrip()
        key, sep, rest = stripped.partition("=")
        key = key.strip()
        if not sep or not _KEY_RE.fullmatch(key):
            raise ValueError(f"line {lineno}: expected KEY=VALUE")
        if key in specs:
            raise ValueError(f"line {lineno}: duplicate key {key!r}")
        value, comment = _split_value(rest.lstrip(), lineno)
        var_type, required = _parse_annotations(comment, lineno)
        specs[key] = EnvVarSpec(key, var_type, required, value, lineno)
    return specs


def check_env_contract(
    specs: Mapping[str, EnvVarSpec], candidate: Mapping[str, str]
) -> List[Diagnostic]:
    """Compare ``candidate`` with ``specs`` and return sorted diagnostics."""
    diagnostics: List[Diagnostic] = []
    for name, spec in specs.items():
        if name not in candidate:
            if spec.required:
                diagnostics.append(
                    Diagnostic("missing", name, "required key is not set")
                )
            continue
        value = candidate[name]
        if not isinstance(value, str):
            raise TypeError(f"value for {name!r} must be a string")
        if not _matches_type(spec.type, value):
            shown = repr(MASK) if spec.sensitive else repr(value)
            diagnostics.append(
                Diagnostic(
                    "type_mismatch", name, f"expected {spec.type}, got {shown}"
                )
            )
    for name in candidate:
        if name not in specs:
            diagnostics.append(
                Diagnostic("extra", name, "key is not documented in .env.example")
            )
    diagnostics.sort(key=lambda d: (d.key, _CODE_ORDER[d.code]))
    return diagnostics


def format_report(diagnostics: List[Diagnostic]) -> str:
    """Render diagnostics one per line, or ``OK`` when there are none."""
    if not diagnostics:
        return "OK"
    return "\n".join(str(diagnostic) for diagnostic in diagnostics)


def _split_value(rest: str, lineno: int) -> Tuple[str, str]:
    """Split the text after ``=`` into the value and its trailing comment."""
    if rest[:1] in ("'", '"'):
        value, end = _read_quoted(rest, lineno)
        tail = rest[end:].strip()
        if tail and not tail.startswith("#"):
            raise ValueError(f"line {lineno}: unexpected text after quoted value")
        return value, tail[1:]
    match = re.search(r"(?:^|\s)#", rest)
    if match is None:
        return rest.strip(), ""
    return rest[: match.start()].strip(), rest[match.end() :]


def _read_quoted(rest: str, lineno: int) -> Tuple[str, int]:
    """Read a quoted value starting at ``rest[0]``; return it and the end index."""
    quote = rest[0]
    chars: List[str] = []
    index = 1
    while index < len(rest):
        char = rest[index]
        if char == quote:
            return "".join(chars), index + 1
        if quote == '"' and char == "\\" and index + 1 < len(rest):
            escaped = rest[index + 1]
            chars.append(_DOUBLE_QUOTE_ESCAPES.get(escaped, "\\" + escaped))
            index += 2
            continue
        chars.append(char)
        index += 1
    raise ValueError(f"line {lineno}: unterminated quoted value")


def _parse_annotations(comment: str, lineno: int) -> Tuple[str, bool]:
    match = _TYPE_RE.search(comment)
    var_type = match.group(1).lower() if match else "str"
    if var_type not in SUPPORTED_TYPES:
        raise ValueError(f"line {lineno}: unknown type {var_type!r}")
    return var_type, _OPTIONAL_RE.search(comment) is None


def _matches_type(var_type: str, value: str) -> bool:
    if var_type == "int":
        return _INT_RE.fullmatch(value.strip()) is not None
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
