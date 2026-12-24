"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into ordered :class:`EnvVarSpec` entries, and
:func:`check_env_contract` validates a candidate mapping (``os.environ`` by
default) against them, returning a :class:`ContractReport` whose diagnostics
are sorted by key and kind.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Entries are ``KEY=VALUE`` with an optional ``export`` prefix.  Keys match
  ``[A-Za-z_][A-Za-z0-9_]*``; a duplicate key raises :class:`ValueError`.
- Values may be double-quoted (``\\"``, ``\\\\`` and ``\\n`` escapes), single-quoted
  (literal) or unquoted.  An unquoted value ends at a ``#`` that starts the
  value or follows whitespace; anything after a closing quote must be a comment.
- An inline comment may carry a type annotation, ``# type: int``, where the
  type is one of ``str`` (the default), ``int``, ``bool``, ``url`` or
  ``secret``, and/or the word ``optional``.  Keys are required unless marked
  ``optional``.

Diagnostics
-----------
- ``missing``: a required key is absent or empty in the candidate;
- ``extra``: the candidate holds a key the example does not document;
- ``type_mismatch``: a non-empty value does not match its annotated type.

Values of ``secret``-annotated keys and of keys with a sensitive name (for
example ``DB_PASSWORD`` or ``API_TOKEN``) are replaced with :data:`MASK` in
every message, and as a safety net any occurrence of such a raw value is
scrubbed from all messages, so raw secrets never appear in the report.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

MASK = "***"

MISSING = "missing"
EXTRA = "extra"
TYPE_MISMATCH = "type_mismatch"
KINDS = (MISSING, EXTRA, TYPE_MISMATCH)

TYPES = ("str", "int", "bool", "url", "secret")

SENSITIVE_NAME_PARTS = frozenset(
    {
        "APIKEY",
        "AUTH",
        "COOKIE",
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
        "SESSION",
        "TOKEN",
    }
)

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_ENTRY_RE = re.compile(r"^(?:export\s+)?(?P<key>[^=\s]+)\s*=\s*(?P<rest>.*)$")
_TYPE_RE = re.compile(r"\btype\s*:\s*(?P<type>[A-Za-z]+)", re.IGNORECASE)
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_INLINE_COMMENT_RE = re.compile(r"(?:^|\s)#")
_INT_RE = re.compile(r"[+-]?\d+")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n"}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key from a ``.env.example`` file."""

    name: str
    type: str = "str"
    required: bool = True
    default: str = ""
    line: int = 0

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class Diagnostic:
    """One contract violation; ``message`` never holds a raw secret value."""

    kind: str
    key: str
    message: str

    def render(self) -> str:
        return f"{self.kind}: {self.key}: {self.message}"


@dataclass(frozen=True)
class ContractReport:
    diagnostics: tuple[Diagnostic, ...]

    @property
    def ok(self) -> bool:
        return not self.diagnostics

    def render(self) -> str:
        if self.ok:
            return "env contract OK"
        return "\n".join(diagnostic.render() for diagnostic in self.diagnostics)


def is_sensitive_name(name: str) -> bool:
    """Return whether any ``_``-separated part of ``name`` looks sensitive."""
    return any(part in SENSITIVE_NAME_PARTS for part in name.upper().split("_"))


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order."""
    specs: dict[str, EnvVarSpec] = {}
    for number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _ENTRY_RE.match(line)
        if match is None or not _KEY_RE.fullmatch(match["key"]):
            raise ValueError(f"line {number}: expected KEY=VALUE")
        key = match["key"]
        if key in specs:
            raise ValueError(f"line {number}: duplicate key {key}")
        value, comment = _split_value(match["rest"], number)
        specs[key] = EnvVarSpec(
            name=key,
            type=_annotated_type(comment, number),
            required=_OPTIONAL_RE.search(comment) is None,
            default=value,
            line=number,
        )
    return specs


def load_env_example(path: str | Path) -> dict[str, EnvVarSpec]:
    return parse_env_example(Path(path).read_text(encoding="utf-8"))


def check_env_contract(
    contract: str | Mapping[str, EnvVarSpec],
    candidate: Mapping[str, str] | None = None,
) -> ContractReport:
    """Validate ``candidate`` (default ``os.environ``) against ``contract``.

    ``contract`` is ``.env.example`` text or the result of
    :func:`parse_env_example`.
    """
    specs = parse_env_example(contract) if isinstance(contract, str) else contract
    values = dict(os.environ if candidate is None else candidate)
    for key, value in values.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("candidate keys and values must be strings")

    diagnostics: list[Diagnostic] = []
    for key, spec in specs.items():
        value = values.get(key, "")
        if not value:
            if spec.required:
                state = "is empty" if key in values else "is not set"
                diagnostics.append(Diagnostic(MISSING, key, f"required key {state}"))
            continue
        if not _matches_type(value, spec.type):
            shown = MASK if spec.sensitive else repr(value)
            message = f"expected {spec.type}, got {shown}"
            diagnostics.append(Diagnostic(TYPE_MISMATCH, key, message))
    for key in values.keys() - specs.keys():
        diagnostics.append(Diagnostic(EXTRA, key, "not documented in .env.example"))

    secrets = {
        value
        for key, value in values.items()
        if value and (specs[key].sensitive if key in specs else is_sensitive_name(key))
    }
    diagnostics = [_scrub(diagnostic, secrets) for diagnostic in diagnostics]
    diagnostics.sort(key=lambda d: (d.key, KINDS.index(d.kind)))
    return ContractReport(tuple(diagnostics))


def _split_value(rest: str, number: int) -> tuple[str, str]:
    """Split the text after ``=`` into its value and inline comment."""
    if rest[:1] in ('"', "'"):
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
            raise ValueError(f"line {number}: unterminated quoted value")
        trailing = rest[index + 1 :].strip()
        if trailing and not trailing.startswith("#"):
            raise ValueError(f"line {number}: unexpected text after quoted value")
        return "".join(chars), trailing[1:]
    comment = _INLINE_COMMENT_RE.search(rest)
    if comment is None:
        return rest.strip(), ""
    return rest[: comment.start()].strip(), rest[comment.end() :]


def _annotated_type(comment: str, number: int) -> str:
    match = _TYPE_RE.search(comment)
    if match is None:
        return "str"
    declared = match["type"].lower()
    if declared not in TYPES:
        raise ValueError(f"line {number}: unknown type {match['type']!r}")
    return declared


def _matches_type(value: str, declared: str) -> bool:
    if declared == "int":
        return _INT_RE.fullmatch(value) is not None
    if declared == "bool":
        return value.lower() in _BOOL_VALUES
    if declared == "url":
        try:
            parts = urlsplit(value)
        except ValueError:
            return False
        return bool(parts.scheme and parts.netloc)
    return True


def _scrub(diagnostic: Diagnostic, secrets: set[str]) -> Diagnostic:
    message = diagnostic.message
    for secret in sorted(secrets, key=len, reverse=True):
        message = message.replace(secret, MASK)
    return Diagnostic(diagnostic.kind, diagnostic.key, message)
