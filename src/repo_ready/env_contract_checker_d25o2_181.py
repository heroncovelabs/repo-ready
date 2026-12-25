"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic: :func:`parse_env_example` turns the
text of a ``.env.example`` file into :class:`EnvVarSpec` entries and
:func:`check_env_contract` compares a candidate mapping (for example
``os.environ``) with them, returning a sorted list of :class:`Diagnostic`.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Each other line is ``KEY=value``, optionally prefixed with ``export``.
  Keys must match ``[A-Za-z_][A-Za-z0-9_]*`` and may appear only once.
- Values may be unquoted, single-quoted (taken literally) or double-quoted
  (``\\"``, ``\\\\``, ``\\n`` and ``\\t`` escapes are understood).
- An inline comment follows the value: after whitespace for unquoted values,
  anywhere after the closing quote for quoted ones.  Inside it,
  ``type: int|bool|url|secret`` sets the variable type (``str`` otherwise) and
  the word ``optional`` marks the variable as not required, for example
  ``PORT=8080  # type: int`` or ``SENTRY_DSN=  # type: url, optional``.

Malformed lines raise :class:`EnvExampleError` with the line number only, so a
default value never leaks into the error message.

Diagnostics
-----------
- ``missing_required``: a required key is absent from the candidate;
- ``undocumented_key``: the candidate holds a key the contract does not list;
- ``type_mismatch``: a value does not match its declared type.

Values of ``secret``-typed variables and of variables whose name looks
sensitive (``PASSWORD``, ``TOKEN``, ``API_KEY``...) are replaced by
:data:`MASK` in every diagnostic, so raw secrets never appear in the output.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

MASK = "***"

SUPPORTED_TYPES = ("str", "int", "bool", "url", "secret")

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z_]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_SENSITIVE_RE = re.compile(
    r"SECRET|PASSWORD|PASSWD|PWD|TOKEN|API_?KEY|PRIVATE_?KEY|ACCESS_?KEY|CREDENTIAL|AUTH",
    re.IGNORECASE,
)
_INT_RE = re.compile(r"[+-]?\d+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n", "t": "\t"}


class EnvExampleError(ValueError):
    """Raised for a malformed ``.env.example`` line."""

    def __init__(self, line: int, reason: str) -> None:
        super().__init__(f"line {line}: {reason}")
        self.line = line
        self.reason = reason


@dataclass(frozen=True)
class EnvVarSpec:
    """One variable documented in ``.env.example``."""

    name: str
    default: str
    type: str = "str"
    required: bool = True
    line: int = 0

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class Diagnostic:
    """A contract violation; ``message`` never holds an unmasked secret."""

    code: str
    key: str
    message: str

    def __str__(self) -> str:
        return f"{self.code}: {self.key}: {self.message}"


def is_sensitive_name(name: str) -> bool:
    """Return whether a variable name suggests its value is a secret."""
    return _SENSITIVE_RE.search(name) is not None


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order."""
    specs: dict[str, EnvVarSpec] = {}
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export ") or line.startswith("export\t"):
            line = line[len("export") :].lstrip()
        key, sep, rest = line.partition("=")
        key = key.strip()
        if not sep:
            raise EnvExampleError(number, "expected KEY=value")
        if not _KEY_RE.fullmatch(key):
            raise EnvExampleError(number, "invalid key name")
        if key in specs:
            raise EnvExampleError(number, f"duplicate key {key}")
        value, comment = _split_value(rest.strip(), number)
        var_type, required = _parse_annotation(comment, number)
        specs[key] = EnvVarSpec(key, value, var_type, required, number)
    return specs


def _split_value(rest: str, number: int) -> tuple[str, str]:
    """Split the text after ``=`` into its value and inline comment."""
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
                char = _ESCAPES.get(rest[index], "\\" + rest[index])
            chars.append(char)
            index += 1
        else:
            raise EnvExampleError(number, "unterminated quoted value")
        trailing = rest[index + 1 :].strip()
        if trailing and not trailing.startswith("#"):
            raise EnvExampleError(number, "unexpected text after quoted value")
        return "".join(chars), trailing[1:]
    if rest.startswith("#"):
        return "", rest[1:]
    match = re.search(r"\s#", rest)
    if match is None:
        return rest, ""
    return rest[: match.start()].rstrip(), rest[match.end() :]


def _parse_annotation(comment: str, number: int) -> tuple[str, bool]:
    match = _TYPE_RE.search(comment)
    var_type = match.group(1).lower() if match else "str"
    if var_type not in SUPPORTED_TYPES:
        raise EnvExampleError(number, f"unsupported type {var_type!r}")
    return var_type, _OPTIONAL_RE.search(comment) is None


def matches_type(value: str, var_type: str) -> bool:
    """Return whether ``value`` is valid for the declared ``var_type``."""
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


def mask_value(name: str, value: str, spec: EnvVarSpec | None = None) -> str:
    """Return ``value`` for display, or :data:`MASK` when it is sensitive."""
    sensitive = spec.sensitive if spec is not None else is_sensitive_name(name)
    return MASK if sensitive else repr(value)


def check_env_contract(
    specs: Mapping[str, EnvVarSpec], candidate: Mapping[str, str]
) -> list[Diagnostic]:
    """Validate ``candidate`` against ``specs``; diagnostics sorted by key/code."""
    diagnostics: list[Diagnostic] = []
    for key, spec in specs.items():
        if key not in candidate:
            if spec.required:
                diagnostics.append(
                    Diagnostic("missing_required", key, "required key is not set")
                )
            continue
        value = candidate[key]
        if not isinstance(value, str):
            raise TypeError(f"value for {key} must be a string")
        if not matches_type(value, spec.type):
            shown = mask_value(key, value, spec)
            diagnostics.append(
                Diagnostic("type_mismatch", key, f"expected {spec.type}, got {shown}")
            )
    for key in candidate:
        if key not in specs:
            diagnostics.append(
                Diagnostic(
                    "undocumented_key",
                    key,
                    f"not documented in .env.example (value {mask_value(key, candidate[key])})",
                )
            )
    return sorted(diagnostics, key=lambda d: (d.key, d.code))


def format_diagnostics(diagnostics: list[Diagnostic]) -> str:
    """Render diagnostics one per line; no diagnostics give ``""``."""
    return "\n".join(str(diagnostic) for diagnostic in diagnostics)
