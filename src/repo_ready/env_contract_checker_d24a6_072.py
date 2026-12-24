"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into an ordered mapping of :class:`EnvVarSpec`,
and :func:`check_env_contract` compares a candidate mapping (for example
``os.environ``) with it, returning a sorted list of :class:`EnvDiagnostic`.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Entries are ``KEY=value``, optionally prefixed with ``export``.  Keys must
  match ``[A-Za-z_][A-Za-z0-9_]*``.
- Values may be unquoted, ``'single quoted'`` (literal) or ``"double quoted"``
  (``\\"``, ``\\\\``, ``\\n`` and ``\\t`` escapes are decoded).  An unquoted value
  ends at a ``#`` that starts the value or follows whitespace.
- A trailing comment may carry an annotation: ``# type: int``, where the type
  is one of ``str`` (the default), ``int``, ``bool``, ``url`` or ``secret``.
  The word ``optional`` in the comment marks the key as not required.

Malformed lines raise :class:`ValueError` naming the line number.

Diagnostics
-----------
- ``missing``: a required key that is absent or empty in the candidate;
- ``extra``: a candidate key that the contract does not document;
- ``type_mismatch``: a value that does not match the annotated type.

Values in diagnostics are always passed through :func:`mask_value`: values of
``secret``-annotated keys and of keys with a sensitive name (containing a
part such as ``SECRET``, ``TOKEN``, ``PASSWORD`` or ``KEY``) are replaced by
``***``, and passwords embedded in URLs are redacted, so raw secrets never
reach diagnostic output.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit

__all__ = [
    "MASK",
    "SUPPORTED_TYPES",
    "EnvDiagnostic",
    "EnvVarSpec",
    "check_env_contract",
    "format_diagnostics",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
]

MASK = "***"
SUPPORTED_TYPES = frozenset({"str", "int", "bool", "url", "secret"})

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z_]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?\d+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_PARTS = frozenset(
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
        "SALT",
        "SECRET",
        "TOKEN",
    }
)
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n", "t": "\t"}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key of a ``.env.example`` file."""

    name: str
    type: str = "str"
    required: bool = True
    line: int = 0
    example: str = field(default="", repr=False)

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvDiagnostic:
    """A contract violation; ``value`` is already masked."""

    code: str
    key: str
    message: str
    value: str | None = None

    def __str__(self) -> str:
        return f"{self.code}: {self.key}: {self.message}"


def is_sensitive_name(name: str) -> bool:
    """Return whether any ``_``-separated part of ``name`` looks sensitive."""
    return any(part in _SENSITIVE_PARTS for part in name.upper().split("_"))


def mask_value(value: str, *, sensitive: bool) -> str:
    """Return ``value`` safe for display: fully masked or URL password redacted."""
    if sensitive:
        return MASK
    try:
        parts = urlsplit(value)
        password = parts.password
    except ValueError:
        return value
    if password is None:
        return value
    netloc = parts.netloc.replace(f":{password}@", f":{MASK}@", 1)
    return parts._replace(netloc=netloc).geturl()


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order."""
    specs: dict[str, EnvVarSpec] = {}
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export") and line[6:7].isspace():
            line = line[6:].lstrip()
        key, sep, rest = line.partition("=")
        key = key.strip()
        if not sep or not _KEY_RE.fullmatch(key):
            raise ValueError(f"line {lineno}: expected KEY=value")
        if key in specs:
            raise ValueError(f"line {lineno}: duplicate key {key}")
        value, comment = _split_value(rest.lstrip(), lineno)
        type_match = _TYPE_RE.search(comment)
        var_type = type_match.group(1).lower() if type_match else "str"
        if var_type not in SUPPORTED_TYPES:
            raise ValueError(f"line {lineno}: unsupported type {var_type!r} for {key}")
        specs[key] = EnvVarSpec(
            name=key,
            type=var_type,
            required=not _OPTIONAL_RE.search(comment),
            line=lineno,
            example=value,
        )
    return specs


def _split_value(rest: str, lineno: int) -> tuple[str, str]:
    """Split the text after ``=`` into the decoded value and its comment."""
    if rest[:1] in {'"', "'"}:
        value, end = _read_quoted(rest, lineno)
        tail = rest[end:].strip()
        if tail and not tail.startswith("#"):
            raise ValueError(f"line {lineno}: unexpected text after quoted value")
        return value, tail[1:]
    match = re.search(r"(?:^|\s)#", rest)
    if match is None:
        return rest.strip(), ""
    return rest[: match.start()].strip(), rest[match.end() :]


def _read_quoted(rest: str, lineno: int) -> tuple[str, int]:
    """Read a quoted value starting at ``rest[0]``; return it and the end index."""
    quote = rest[0]
    chars: list[str] = []
    index = 1
    while index < len(rest):
        char = rest[index]
        if char == quote:
            return "".join(chars), index + 1
        if quote == '"' and char == "\\" and index + 1 < len(rest):
            nxt = rest[index + 1]
            chars.append(_ESCAPES.get(nxt, "\\" + nxt))
            index += 2
            continue
        chars.append(char)
        index += 1
    raise ValueError(f"line {lineno}: unterminated quoted value")


def _matches_type(value: str, var_type: str) -> bool:
    if var_type == "int":
        return _INT_RE.fullmatch(value) is not None
    if var_type == "bool":
        return value.lower() in _BOOL_VALUES
    if var_type == "url":
        try:
            parts = urlsplit(value)
        except ValueError:
            return False
        return bool(parts.scheme and parts.netloc)
    return True


def check_env_contract(
    specs: Mapping[str, EnvVarSpec], candidate: Mapping[str, str]
) -> list[EnvDiagnostic]:
    """Validate ``candidate`` against ``specs``; diagnostics sorted by key and code."""
    diagnostics: list[EnvDiagnostic] = []
    for name, spec in specs.items():
        value = candidate.get(name)
        if value is None or value == "":
            if spec.required:
                diagnostics.append(
                    EnvDiagnostic("missing", name, "required key is not set")
                )
            continue
        if not _matches_type(value, spec.type):
            shown = mask_value(value, sensitive=spec.sensitive)
            diagnostics.append(
                EnvDiagnostic(
                    "type_mismatch",
                    name,
                    f"expected {spec.type}, got {shown!r}",
                    shown,
                )
            )
    for name in candidate:
        if name not in specs:
            shown = mask_value(candidate[name], sensitive=is_sensitive_name(name))
            diagnostics.append(
                EnvDiagnostic(
                    "extra", name, f"undocumented key (value {shown!r})", shown
                )
            )
    return sorted(diagnostics, key=lambda d: (d.key, d.code))


def format_diagnostics(diagnostics: list[EnvDiagnostic]) -> str:
    """Render diagnostics one per line; values inside are already masked."""
    return "\n".join(str(diagnostic) for diagnostic in diagnostics)
