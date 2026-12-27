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
Each non-blank line that does not start with ``#`` is ``KEY=value``, optionally
prefixed with ``export``.  Values may be single- or double-quoted (double
quotes honour backslash escapes); an unquoted value ends at the first ``#``
preceded by whitespace, and a value starting with ``#`` is empty (the rest is
a comment).  A trailing comment may carry an annotation::

    PORT=8080            # type: int
    DEBUG="false"        # type: bool, optional
    DATABASE_URL=        # type: url
    API_TOKEN=           # type: secret

Supported types are ``int``, ``bool``, ``url`` and ``secret``; unannotated keys
accept any string.  Every key is required unless its comment contains the word
``optional``.  Malformed lines, unknown types and duplicate keys raise
:class:`ValueError` naming the line number.

Masking
-------
Values of ``secret``-annotated keys and of keys with a sensitive-looking name
(``PASSWORD``, ``TOKEN``, ``SECRET``, ``API_KEY``...) are replaced with
:data:`MASK` in every diagnostic message, so raw values never appear in output.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping
from urllib.parse import urlsplit

MASK = "****"
SUPPORTED_TYPES = frozenset({"int", "bool", "url", "secret"})

_ASSIGNMENT = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z_]+)")
_OPTIONAL = re.compile(r"\boptional\b", re.IGNORECASE)
_SENSITIVE_NAME = re.compile(
    r"(?:^|_)(?:SECRET|PASSWORD|PASSWD|PWD|TOKEN|KEY|CREDENTIALS?|AUTH|PRIVATE|DSN)(?:_|$)"
)
_INT = re.compile(r"^[+-]?\d+$")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_CODE_ORDER = {"missing": 0, "extra": 1, "type_mismatch": 2}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key of a ``.env.example`` file."""

    name: str
    default: str
    type: str | None
    required: bool
    line: int

    @property
    def is_sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class Diagnostic:
    """One contract violation; ``message`` never holds an unmasked secret."""

    code: str
    key: str
    message: str

    def __str__(self) -> str:
        return f"{self.code}: {self.key}: {self.message}"


def is_sensitive_name(name: str) -> bool:
    """Return whether ``name`` looks like it holds a credential."""
    return _SENSITIVE_NAME.search(name.upper()) is not None


def _split_value(rest: str, line_no: int) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, comment)``."""
    if rest[:1] in ("'", '"'):
        quote = rest[0]
        chars: list[str] = []
        index = 1
        while index < len(rest):
            char = rest[index]
            if quote == '"' and char == "\\" and index + 1 < len(rest):
                escaped = rest[index + 1]
                chars.append({"n": "\n", "t": "\t"}.get(escaped, escaped))
                index += 2
                continue
            if char == quote:
                break
            chars.append(char)
            index += 1
        else:
            raise ValueError(f"line {line_no}: unterminated quoted value")
        remainder = rest[index + 1 :].strip()
        if remainder and not remainder.startswith("#"):
            raise ValueError(f"line {line_no}: unexpected text after quoted value")
        return "".join(chars), remainder[1:]
    if rest.startswith("#"):
        return "", rest[1:]
    match = re.search(r"\s#", rest)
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
        match = _ASSIGNMENT.match(line)
        if match is None:
            raise ValueError(f"line {line_no}: expected KEY=value")
        name, rest = match.groups()
        if name in specs:
            raise ValueError(f"line {line_no}: duplicate key {name}")
        value, comment = _split_value(rest, line_no)
        type_match = _TYPE_ANNOTATION.search(comment)
        var_type = type_match.group(1).lower() if type_match else None
        if var_type is not None and var_type not in SUPPORTED_TYPES:
            raise ValueError(f"line {line_no}: unknown type {var_type!r} for {name}")
        specs[name] = EnvVarSpec(
            name=name,
            default=value,
            type=var_type,
            required=_OPTIONAL.search(comment) is None,
            line=line_no,
        )
    return specs


def load_env_example(path: str | Path) -> dict[str, EnvVarSpec]:
    """Read and parse the ``.env.example`` file at ``path``."""
    return parse_env_example(Path(path).read_text(encoding="utf-8"))


def _type_error(var_type: str | None, value: str) -> str | None:
    """Return why ``value`` does not match ``var_type``, or ``None``."""
    if var_type == "int" and not _INT.match(value.strip()):
        return "expected int"
    if var_type == "bool" and value.strip().lower() not in _BOOL_VALUES:
        return "expected bool (true/false/1/0/yes/no/on/off)"
    if var_type == "url":
        parts = urlsplit(value.strip())
        if not parts.scheme or not parts.netloc:
            return "expected url with scheme and host"
    if var_type == "secret" and not value:
        return "expected non-empty secret"
    return None


def _display(value: str, sensitive: bool) -> str:
    return MASK if sensitive else repr(value)


def check_env_contract(
    specs: Mapping[str, EnvVarSpec], candidate: Mapping[str, str]
) -> list[Diagnostic]:
    """Validate ``candidate`` against ``specs`` and return sorted diagnostics."""
    diagnostics: list[Diagnostic] = []
    for name, spec in specs.items():
        if name not in candidate:
            if spec.required:
                message = f"required key is not set (documented on line {spec.line})"
                diagnostics.append(Diagnostic("missing", name, message))
            continue
        value = candidate[name]
        reason = _type_error(spec.type, value)
        if reason is not None:
            shown = _display(value, spec.is_sensitive)
            diagnostics.append(Diagnostic("type_mismatch", name, f"{reason}, got {shown}"))
    for name in candidate:
        if name not in specs:
            diagnostics.append(Diagnostic("extra", name, "key is not documented in .env.example"))
    diagnostics.sort(key=lambda d: (d.key, _CODE_ORDER[d.code]))
    return diagnostics


def format_report(diagnostics: list[Diagnostic]) -> str:
    """Render diagnostics as one line each, or a success line when empty."""
    if not diagnostics:
        return "env contract OK"
    return "\n".join(str(diagnostic) for diagnostic in diagnostics)
