"""Check a runtime environment against the contract in a ``.env.example`` file.

Pure standard library.  :func:`parse_env_example` turns template text into
:class:`EnvVariable` records and :func:`check_env_contract` compares a candidate
mapping (``os.environ``-like) with them, returning an :class:`EnvContractReport`.
The process environment is never read implicitly.

The template
------------
Blank lines and ``#`` comment lines are skipped.  Other lines must read
``KEY=VALUE``, optionally prefixed with ``export``.  Values may be single quoted
(literal) or double quoted (``\\n``, ``\\r``, ``\\t``, ``\\"``, ``\\$`` and
``\\\\`` escapes) on one line.  An unquoted value ends at a ``#`` that follows
whitespace.  An inline comment may carry annotations::

    PORT=8080              # type: int
    API="https://a.test"   # upstream service, type: url
    TRACE=                 # type: bool, optional

``type`` is one of :data:`TYPES`; a variable without one accepts any string.
Every documented variable is required unless its comment has an ``optional``
item, separated by ``,``, ``;`` or ``#`` or directly following the type.
Malformed lines, unknown or conflicting types and duplicate keys raise
:class:`EnvExampleError`, which gives the line number but never line content.

The candidate
-------------
Values are strings; booleans and numbers are converted to text and ``None``
means unset.  Accepted text per type:

- ``int``: optionally signed ASCII digits;
- ``bool``: ``true/false/1/0/yes/no/on/off`` in any case;
- ``url``: an absolute URL with a scheme and host, without whitespace;
- ``secret``: any non-empty string.

An empty value is a mismatch for a required typed variable and counts as unset
for an optional one.

Diagnostics
-----------
Diagnostics are sorted by kind in :data:`KINDS` order, then by variable name.
Only type mismatches show a value, and it is replaced by :data:`MASK` when the
variable is annotated ``secret`` or has a sensitive name, or when the value has
URL-style credentials or contains the value of a sensitive variable.  Values of
undocumented variables are never shown.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

__all__ = [
    "EXTRA_KEY",
    "KINDS",
    "MASK",
    "MISSING_KEY",
    "TYPES",
    "TYPE_MISMATCH",
    "EnvContractReport",
    "EnvDiagnostic",
    "EnvExampleError",
    "EnvVariable",
    "check_env_contract",
    "is_sensitive_name",
    "load_env_example",
    "parse_env_example",
]

#: Types accepted in a ``# type:`` annotation.
TYPES: tuple[str, ...] = ("int", "bool", "url", "secret")
#: Type of a variable without an annotation.
_STRING = "string"

#: Diagnostic kinds, in report order.
MISSING_KEY = "missing_key"
EXTRA_KEY = "extra_key"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING_KEY, EXTRA_KEY, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Fixed replacement for masked values; it does not reveal their length.
MASK = "***"

#: Upper-case fragments that make a name sensitive.  Broad on purpose: masking
#: a harmless value is cheaper than leaking a real one.
_SENSITIVE_FRAGMENTS = (
    "AUTH",
    "BEARER",
    "COOKIE",
    "CRED",
    "DSN",
    "JWT",
    "KEY",
    "PASS",
    "PRIVATE",
    "PWD",
    "SALT",
    "SECRET",
    "SESSION",
    "SIGNATURE",
    "TOKEN",
)
#: Fragments too short to match anywhere but as a whole ``_``-separated word.
_SENSITIVE_WORDS = frozenset({"OTP", "PAT", "PIN"})

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_LINE_RE = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)")
_SINGLE_QUOTED_RE = re.compile(r"'([^']*)'")
_DOUBLE_QUOTED_RE = re.compile(r'"((?:[^"\\]|\\.)*)"')
_ESCAPE_RE = re.compile(r'\\([nrt"$\\])')
_ESCAPES = {"n": "\n", "r": "\r", "t": "\t"}
_COMMENT_RE = re.compile(r"\s#|^#(?=\s|$)")
_TYPE_RE = re.compile(r"\btype\s*:\s*([^\s,;#]*)", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?[0-9]+")
_BOOLEANS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_CREDENTIALS_RE = re.compile(r":[^@]*@")


class EnvExampleError(ValueError):
    """A ``.env.example`` line cannot be interpreted; ``line`` is 1-based."""

    def __init__(self, line: int, reason: str) -> None:
        super().__init__(f"line {line}: {reason}")
        self.line = line


@dataclass(frozen=True)
class EnvVariable:
    """One documented variable; ``example`` is left out of ``repr``."""

    name: str
    type: str
    required: bool
    line: int
    example: str = field(repr=False)

    @property
    def sensitive(self) -> bool:
        """Whether values of this variable must be masked."""
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvDiagnostic:
    """One contract violation; ``message`` is safe to print."""

    kind: str
    variable: str
    message: str


@dataclass(frozen=True)
class EnvContractReport:
    """Sorted result of :func:`check_env_contract`."""

    diagnostics: tuple[EnvDiagnostic, ...]

    @property
    def ok(self) -> bool:
        """Return ``True`` when the candidate satisfies the contract."""
        return not self.diagnostics

    def format(self) -> str:
        """Return one ``kind: message`` line per diagnostic."""
        if self.ok:
            return "environment matches contract"
        return "\n".join(f"{item.kind}: {item.message}" for item in self.diagnostics)


def is_sensitive_name(name: str) -> bool:
    """Return whether ``name`` suggests that its value is a secret."""
    upper = name.upper()
    return any(fragment in upper for fragment in _SENSITIVE_FRAGMENTS) or not _SENSITIVE_WORDS.isdisjoint(
        re.split(r"[^A-Z0-9]+", upper)
    )


def _split_value(raw: str, line: int) -> tuple[str, str]:
    """Return ``(value, comment)`` for the text after ``=``."""
    stripped = raw.strip()
    if stripped[:1] in ("'", '"'):
        double = stripped[0] == '"'
        match = (_DOUBLE_QUOTED_RE if double else _SINGLE_QUOTED_RE).match(stripped)
        if match is None:
            raise EnvExampleError(line, "unterminated quoted value")
        rest = stripped[match.end() :].strip()
        if rest and not rest.startswith("#"):
            raise EnvExampleError(line, "unexpected text after quoted value")
        value = match.group(1)
        if double:
            value = _ESCAPE_RE.sub(lambda item: _ESCAPES.get(item.group(1), item.group(1)), value)
        return value, rest[1:]
    comment = _COMMENT_RE.search(raw)
    if comment is None:
        return stripped, ""
    return raw[: comment.start()].strip(), raw[comment.end() :]


def _parse_annotations(comment: str, line: int) -> tuple[str, bool]:
    """Return ``(type, required)`` declared by an inline comment."""
    types = {name.lower() for name in _TYPE_RE.findall(comment)}
    if not types <= set(TYPES):
        raise EnvExampleError(line, f"unknown type annotation; expected one of {', '.join(TYPES)}")
    if len(types) > 1:
        raise EnvExampleError(line, "conflicting type annotations")
    items = re.split(r"[,;#]", _TYPE_RE.sub(",", comment))
    required = all(item.strip().lower() != "optional" for item in items)
    return (types.pop() if types else _STRING), required


def parse_env_example(text: str) -> tuple[EnvVariable, ...]:
    """Parse ``.env.example`` text into variables, in file order.

    Raises :class:`EnvExampleError` for a line that cannot be interpreted.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}")
    variables: dict[str, EnvVariable] = {}
    for number, line in enumerate(text.removeprefix(_BOM).split("\n"), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE_RE.fullmatch(stripped)
        if match is None:
            raise EnvExampleError(number, "not a KEY=VALUE assignment")
        name = match.group(1)
        if name in variables:
            raise EnvExampleError(number, f"{name} is already defined on line {variables[name].line}")
        value, comment = _split_value(match.group(2), number)
        var_type, required = _parse_annotations(comment, number)
        variables[name] = EnvVariable(name, var_type, required, number, value)
    return tuple(variables.values())


def load_env_example(path: str | os.PathLike[str]) -> tuple[EnvVariable, ...]:
    """Parse the UTF-8 ``.env.example`` file at ``path``."""
    return parse_env_example(Path(path).read_text(encoding="utf-8"))


def _candidate_values(candidate: Mapping[str, object]) -> dict[str, str]:
    """Return the set variables of ``candidate`` as text."""
    if not isinstance(candidate, Mapping):
        raise TypeError(f"candidate must be a mapping, got {type(candidate).__name__}")
    values: dict[str, str] = {}
    for name, value in candidate.items():
        if not isinstance(name, str):
            raise TypeError(f"variable names must be strings, got {type(name).__name__}")
        if value is None:
            continue
        if isinstance(value, bool):
            values[name] = "true" if value else "false"
        elif isinstance(value, (str, int, float)):
            values[name] = str(value)
        else:
            raise TypeError(f"value of {name!r} must be a string, number or boolean, got {type(value).__name__}")
    return values


def _is_url(value: str) -> bool:
    if any(char.isspace() for char in value):
        return False
    try:
        parts = urlsplit(value)
        parts.port  # noqa: B018 - raises ValueError for an invalid port
    except ValueError:
        return False
    return bool(parts.scheme and parts.hostname)


def _matches_type(value: str, var_type: str) -> bool:
    if var_type == "int":
        return _INT_RE.fullmatch(value) is not None
    if var_type == "bool":
        return value.lower() in _BOOLEANS
    if var_type == "url":
        return _is_url(value)
    if var_type == "secret":
        return bool(value)
    return True


def _display(variable: EnvVariable, value: str, secrets: set[str]) -> str:
    """Return ``value`` for a message, masked when it could be a secret."""
    if variable.sensitive or _CREDENTIALS_RE.search(value) or any(secret in value for secret in secrets):
        return MASK
    return repr(value)


def check_env_contract(example_text: str, candidate: Mapping[str, object]) -> EnvContractReport:
    """Check ``candidate`` against ``.env.example`` text; see the module docstring.

    Raises :class:`EnvExampleError` for a malformed template and
    :class:`TypeError` for arguments of the wrong type.
    """
    variables = {variable.name: variable for variable in parse_env_example(example_text)}
    values = _candidate_values(candidate)

    secrets = {variable.example for variable in variables.values() if variable.sensitive}
    for name, value in values.items():
        if variables[name].sensitive if name in variables else is_sensitive_name(name):
            secrets.add(value)
    secrets.discard("")

    diagnostics: list[EnvDiagnostic] = []
    for name, variable in variables.items():
        value = values.get(name)
        if value is None:
            if variable.required:
                message = f"{name} is required (documented on line {variable.line}) but not set"
                diagnostics.append(EnvDiagnostic(MISSING_KEY, name, message))
        elif not value and not variable.required:
            continue
        elif not _matches_type(value, variable.type):
            message = f"{name} must be of type {variable.type}, got {_display(variable, value, secrets)}"
            diagnostics.append(EnvDiagnostic(TYPE_MISMATCH, name, message))
    for name in values:
        if name not in variables:
            message = f"{name!r} is set but not documented in .env.example"
            diagnostics.append(EnvDiagnostic(EXTRA_KEY, name, message))
    diagnostics.sort(key=lambda item: (_KIND_ORDER[item.kind], item.variable))
    return EnvContractReport(tuple(diagnostics))
