"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into an ordered mapping of :class:`EnvSpec`,
and :func:`check_env_contract` compares a candidate mapping (for example
``os.environ``) with it, returning sorted :class:`EnvDiagnostic` findings:

- ``missing``: a required key of the contract is absent from the candidate;
- ``extra``: the candidate holds a key the contract does not document;
- ``type_mismatch``: a value does not match the key's annotated type.

The ``.env.example`` format
---------------------------
One ``KEY=VALUE`` assignment per line, optionally prefixed with ``export``.
Blank lines and lines starting with ``#`` are ignored.  Values may be bare,
single-quoted (taken literally) or double-quoted (``\\n``, ``\\t``, ``\\r``,
``\\"`` and ``\\\\`` escapes).  A bare value ends at the first ``#`` that starts
it or is preceded by whitespace, so ``URL=http://host/#frag`` keeps its
fragment and ``TOKEN=  # type: secret`` has an empty value.

The trailing comment may annotate the key:

- ``# type: int|bool|url|secret|str`` sets the expected type (default ``str``);
- the word ``optional`` marks the key as not required (``# type: int optional``).

Malformed lines raise :class:`ValueError` naming the line number (and the key,
when one was parsed), never the value.

Masking
-------
A value is sensitive when its key is annotated ``secret`` or its name looks
sensitive (``PASSWORD``, ``TOKEN``, ``API_KEY``, ...; see
:func:`is_sensitive_name`).  Sensitive values are replaced by :data:`MASK` in
every diagnostic and in :func:`format_report`, so raw secrets never appear.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

__all__ = [
    "EXTRA",
    "KINDS",
    "MASK",
    "MISSING",
    "TYPES",
    "TYPE_MISMATCH",
    "EnvDiagnostic",
    "EnvSpec",
    "check_env_contract",
    "format_report",
    "is_sensitive_name",
    "parse_env_example",
]

#: Diagnostic kinds, in report order.
MISSING = "missing"
EXTRA = "extra"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING, EXTRA, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Supported type annotations.
TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")

#: Replacement shown for every sensitive value; fixed so the length never leaks.
MASK = "****"

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_ASSIGNMENT = re.compile(r"(?:export\s+)?([^=\s]+)\s*=\s*(.*)")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z]+)")
_OPTIONAL = re.compile(r"\boptional\b", re.IGNORECASE)
_SENSITIVE_NAME = re.compile(
    r"SECRET|PASSWORD|PASSWD|PWD|TOKEN|API_?KEY|PRIVATE_?KEY|ACCESS_?KEY|CREDENTIAL|AUTH|COOKIE|SESSION|SALT|DSN",
    re.IGNORECASE,
)
_INT = re.compile(r"[+-]?[0-9]+")
_BOOLS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_ESCAPES = {"n": "\n", "t": "\t", "r": "\r", '"': '"', "\\": "\\"}


@dataclass(frozen=True)
class EnvSpec:
    """One documented key of a ``.env.example`` file."""

    name: str
    type: str = "str"
    required: bool = True
    line: int = 0
    default: str = ""

    @property
    def sensitive(self) -> bool:
        """Whether values of this key must be masked."""
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvDiagnostic:
    """One finding of :func:`check_env_contract`.

    ``value`` is the offending value as safe to display: :data:`MASK` for a
    sensitive key, ``None`` when no value is involved (``missing``).
    """

    kind: str
    key: str
    message: str
    value: str | None = None


def is_sensitive_name(name: str) -> bool:
    """Whether ``name`` looks like it holds a credential (case-insensitive)."""
    return bool(_SENSITIVE_NAME.search(name))


def _parse_quoted(rest: str, line_number: int) -> tuple[str, str]:
    """Return ``(value, remainder)`` for ``rest`` starting with a quote."""
    quote = rest[0]
    chars: list[str] = []
    index = 1
    while index < len(rest):
        char = rest[index]
        if quote == '"' and char == "\\" and index + 1 < len(rest):
            escaped = rest[index + 1]
            chars.append(_ESCAPES.get(escaped, "\\" + escaped))
            index += 2
            continue
        if char == quote:
            return "".join(chars), rest[index + 1 :]
        chars.append(char)
        index += 1
    raise ValueError(f"line {line_number}: unterminated quoted value")


def _split_value(rest: str, line_number: int) -> tuple[str, str]:
    """Return ``(value, comment)`` for the text after ``=``."""
    if rest[:1] in ("'", '"'):
        value, remainder = _parse_quoted(rest, line_number)
        remainder = remainder.strip()
        if remainder and not remainder.startswith("#"):
            raise ValueError(f"line {line_number}: unexpected text after quoted value")
        return value, remainder[1:]
    match = re.search(r"(?:^|\s)#", rest)
    if match is None:
        return rest.strip(), ""
    return rest[: match.start()].strip(), rest[match.end() :]


def parse_env_example(text: str) -> dict[str, EnvSpec]:
    """Parse ``.env.example`` text into an ordered ``{name: EnvSpec}`` mapping.

    Raises:
        ValueError: On a line that is not an assignment, an invalid or
            duplicate key, an unterminated quote or an unknown type.
    """
    specs: dict[str, EnvSpec] = {}
    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _ASSIGNMENT.fullmatch(line)
        if match is None:
            raise ValueError(f"line {line_number}: expected KEY=VALUE")
        name, rest = match.groups()
        if not _KEY.fullmatch(name):
            raise ValueError(f"line {line_number}: invalid key {name!r}")
        if name in specs:
            raise ValueError(f"line {line_number}: duplicate key {name!r}")
        default, comment = _split_value(rest, line_number)
        type_match = _TYPE_ANNOTATION.search(comment)
        type_name = type_match.group(1).lower() if type_match else "str"
        if type_name not in TYPES:
            raise ValueError(f"line {line_number}: unknown type {type_name!r} for {name!r}")
        specs[name] = EnvSpec(
            name=name,
            type=type_name,
            required=not _OPTIONAL.search(comment),
            line=line_number,
            default=default,
        )
    return specs


def _type_error(type_name: str, value: str) -> str | None:
    """Return why ``value`` is not a valid ``type_name``, or ``None`` if it is."""
    if type_name == "int" and not _INT.fullmatch(value.strip()):
        return "expected an integer"
    if type_name == "bool" and value.strip().lower() not in _BOOLS:
        return "expected a boolean (true/false/1/0/yes/no/on/off)"
    if type_name == "url":
        parts = urlsplit(value.strip())
        if not parts.scheme or not parts.netloc:
            return "expected an absolute URL with scheme and host"
    if type_name == "secret" and not value:
        return "expected a non-empty secret"
    return None


def _display(value: str, sensitive: bool) -> str:
    return MASK if sensitive else repr(value)


def check_env_contract(
    specs: Mapping[str, EnvSpec], env: Mapping[str, str]
) -> list[EnvDiagnostic]:
    """Validate the candidate ``env`` mapping against parsed ``specs``.

    Returns diagnostics sorted by kind (:data:`KINDS` order) then key, so the
    result never depends on mapping order.  Sensitive values are masked.

    Raises:
        TypeError: When a key or value of ``env`` is not a string.
    """
    diagnostics: list[EnvDiagnostic] = []
    for key, value in env.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError(f"env keys and values must be strings (key {key!r})")
        spec = specs.get(key)
        if spec is None:
            sensitive = is_sensitive_name(key)
            shown = _display(value, sensitive)
            diagnostics.append(
                EnvDiagnostic(EXTRA, key, f"{key} = {shown} is not documented in .env.example", shown)
            )
            continue
        reason = _type_error(spec.type, value)
        if reason is not None:
            shown = _display(value, spec.sensitive)
            diagnostics.append(
                EnvDiagnostic(TYPE_MISMATCH, key, f"{key} = {shown}: {reason} ({spec.type})", shown)
            )
    for name, spec in specs.items():
        if spec.required and name not in env:
            diagnostics.append(
                EnvDiagnostic(MISSING, name, f"{name} is required (line {spec.line}) but not set")
            )
    return sorted(diagnostics, key=lambda item: (_KIND_ORDER[item.kind], item.key))


def format_report(diagnostics: list[EnvDiagnostic]) -> str:
    """Render diagnostics as ``kind: message`` lines, or ``env contract OK`` when empty."""
    if not diagnostics:
        return "env contract OK"
    return "\n".join(f"{item.kind}: {item.message}" for item in diagnostics)
