"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into :class:`EnvVarSpec` entries and
:func:`check_env_contract` compares a candidate mapping (for example
``os.environ``) with them, returning a sorted list of :class:`Diagnostic`.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Every other line is ``KEY=value``, optionally prefixed with ``export``.
- A value may be unquoted, ``"double quoted"`` (``\\"``, ``\\\\``, ``\\n`` and
  ``\\t`` escapes are decoded) or ``'single quoted'`` (taken literally).  A
  ``#`` inside quotes is part of the value; in an unquoted value it starts a
  comment only when preceded by whitespace.
- The trailing comment may annotate the key: ``# type: int``, ``bool``,
  ``url`` or ``secret`` sets its type, and the word ``optional`` marks it as not
  required, e.g. ``PORT=8080  # type: int, optional``.  Keys are required and
  untyped (any string) by default.

Malformed lines, unknown types and duplicate keys raise :class:`ValueError`
naming the line number.

Diagnostics
-----------
- ``missing``: a required key is absent from the candidate mapping;
- ``extra``: the candidate mapping holds a key the contract does not document;
- ``type_mismatch``: a value does not match the key's annotated type.

Values of ``secret``-typed keys and of keys with a sensitive name (containing
``SECRET``, ``PASSWORD``, ``TOKEN``, ``API_KEY``, ``PRIVATE_KEY`` and similar)
are replaced with :data:`MASK` in every diagnostic message, so raw values never
appear in the output.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

MISSING = "missing"
EXTRA = "extra"
TYPE_MISMATCH = "type_mismatch"

TYPES = ("int", "bool", "url", "secret")
MASK = "********"

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_LINE_RE = re.compile(r"(?:export\s+)?(?P<key>[^=\s]+)\s*=\s*(?P<rest>.*)")
_TYPE_RE = re.compile(r"\btype\s*:\s*(?P<type>[A-Za-z_]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_SENSITIVE_RE = re.compile(
    r"SECRET|PASSWORD|PASSWD|PASSPHRASE|TOKEN|API_?KEY|PRIVATE_?KEY|"
    r"ACCESS_?KEY|CREDENTIAL|AUTH|COOKIE|SESSION_?KEY|SALT|SIGNATURE",
    re.IGNORECASE,
)
_INT_RE = re.compile(r"[+-]?\d+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n", "t": "\t"}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key; ``example`` is kept out of ``repr`` to avoid leaks."""

    name: str
    type: str | None = None
    required: bool = True
    example: str = field(default="", repr=False)

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True, order=True)
class Diagnostic:
    key: str
    kind: str
    message: str

    def __str__(self) -> str:
        return f"{self.kind}: {self.message}"


def is_sensitive_name(name: str) -> bool:
    return bool(_SENSITIVE_RE.search(name))


def _split_value(rest: str, lineno: int) -> tuple[str, str]:
    """Return ``(value, comment)`` for the text after ``=``."""
    if rest[:1] in ("'", '"'):
        quote = rest[0]
        chars: list[str] = []
        index = 1
        while index < len(rest):
            char = rest[index]
            if char == quote:
                break
            if quote == '"' and char == "\\" and index + 1 < len(rest):
                index += 1
                chars.append(_ESCAPES.get(rest[index], "\\" + rest[index]))
            else:
                chars.append(char)
            index += 1
        else:
            raise ValueError(f"line {lineno}: unterminated {quote} quoted value")
        trailing = rest[index + 1 :].strip()
        if trailing and not trailing.startswith("#"):
            raise ValueError(f"line {lineno}: unexpected text after quoted value")
        return "".join(chars), trailing[1:]
    match = re.search(r"(?:^|\s)#", rest)
    if match is None:
        return rest.strip(), ""
    return rest[: match.start()].strip(), rest[match.end() :]


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order."""
    specs: dict[str, EnvVarSpec] = {}
    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _LINE_RE.fullmatch(line)
        if match is None or not _KEY_RE.fullmatch(match["key"]):
            raise ValueError(f"line {lineno}: expected KEY=value")
        key = match["key"]
        if key in specs:
            raise ValueError(f"line {lineno}: duplicate key {key}")
        value, comment = _split_value(match["rest"], lineno)
        type_match = _TYPE_RE.search(comment)
        var_type = type_match["type"].lower() if type_match else None
        if var_type is not None and var_type not in TYPES:
            raise ValueError(f"line {lineno}: unknown type {type_match['type']!r} for {key}")
        specs[key] = EnvVarSpec(
            name=key,
            type=var_type,
            required=not _OPTIONAL_RE.search(comment),
            example=value,
        )
    return specs


def parse_env_example_file(path: str | Path) -> dict[str, EnvVarSpec]:
    return parse_env_example(Path(path).read_text(encoding="utf-8"))


def _matches_type(value: str, var_type: str | None) -> bool:
    if var_type == "int":
        return bool(_INT_RE.fullmatch(value.strip()))
    if var_type == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if var_type == "url":
        parts = urlsplit(value.strip())
        return bool(parts.scheme and parts.netloc)
    if var_type == "secret":
        return value != ""
    return True


def check_env_contract(
    specs: Mapping[str, EnvVarSpec], env: Mapping[str, str]
) -> list[Diagnostic]:
    """Compare ``env`` with ``specs`` and return diagnostics sorted by key and kind."""
    diagnostics: list[Diagnostic] = []
    for name, spec in specs.items():
        if name not in env:
            if spec.required:
                diagnostics.append(
                    Diagnostic(name, MISSING, f"{name} is required but not set")
                )
            continue
        value = env[name]
        if not isinstance(value, str):
            raise TypeError(f"value for {name} must be a string")
        if not _matches_type(value, spec.type):
            shown = MASK if spec.sensitive else repr(value)
            diagnostics.append(
                Diagnostic(
                    name,
                    TYPE_MISMATCH,
                    f"{name} expected {spec.type}, got {shown}",
                )
            )
    for name in env:
        if name not in specs:
            diagnostics.append(
                Diagnostic(name, EXTRA, f"{name} is set but not documented")
            )
    return sorted(diagnostics)


def format_diagnostics(diagnostics: list[Diagnostic]) -> str:
    """Render diagnostics one per line; messages are already masked."""
    return "\n".join(str(diagnostic) for diagnostic in diagnostics)
