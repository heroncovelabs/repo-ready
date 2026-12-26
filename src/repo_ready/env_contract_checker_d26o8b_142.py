"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` reads
``.env.example`` text into :class:`EnvSpec` entries and
:func:`check_env_contract` compares a candidate mapping (for example
``dict(os.environ)``) with them, returning a sorted list of
:class:`EnvDiagnostic`.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Entries are ``KEY=value``, optionally prefixed with ``export``.
- Values may be single- or double-quoted; a ``#`` inside quotes is part of the
  value.  In unquoted values a ``#`` at the start or after whitespace starts an
  inline comment.
- An inline comment may annotate the entry: ``# type: int``, ``# type: bool``,
  ``# type: url`` or ``# type: secret``.  The word ``optional`` in the comment
  marks the key as not required (``# type: int, optional``).  Keys are
  required by default.

Diagnostics
-----------
- ``missing_key``: a required key is absent from the candidate mapping;
- ``extra_key``: the candidate mapping holds a key the contract does not
  document;
- ``type_mismatch``: a present value does not match the annotated type.

Values of ``secret``-annotated keys and of keys with a sensitive-looking name
(``PASSWORD``, ``TOKEN``, ``API_KEY``, ...) are replaced with :data:`MASK` in
every diagnostic, so raw values never appear in reports.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any
from urllib.parse import urlsplit

__all__ = [
    "EXTRA_KEY",
    "KINDS",
    "MASK",
    "MISSING_KEY",
    "TYPE_MISMATCH",
    "TYPES",
    "EnvDiagnostic",
    "EnvSpec",
    "check_env_contract",
    "check_env_example",
    "format_diagnostics",
    "is_sensitive_name",
    "parse_env_example",
]

#: Diagnostic kinds, in report order.
MISSING_KEY = "missing_key"
EXTRA_KEY = "extra_key"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING_KEY, EXTRA_KEY, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Supported ``# type:`` annotations.
TYPES: tuple[str, ...] = ("int", "bool", "url", "secret")

#: Replacement shown for every masked value; it does not reveal the length.
MASK = "********"

_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z_]+)")
_OPTIONAL = re.compile(r"\boptional\b", re.IGNORECASE)
_SENSITIVE_NAME = re.compile(
    r"SECRET|PASSW(?:OR)?D|PWD|TOKEN|API_?KEY|PRIVATE_?KEY|ACCESS_?KEY|CREDENTIAL|AUTH|COOKIE|SESSION|SALT",
    re.IGNORECASE,
)
_INT = re.compile(r"[+-]?\d+")
_BOOLS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})


@dataclass(frozen=True)
class EnvSpec:
    """One documented key of a ``.env.example`` file.

    ``type`` is one of :data:`TYPES` or ``None`` for an unannotated key.  The
    example ``default`` is kept out of ``repr`` because it may hold a secret.
    """

    name: str
    type: str | None
    required: bool
    line: int
    default: str = field(default="", repr=False)

    @property
    def sensitive(self) -> bool:
        """Whether values of this key must be masked in diagnostics."""
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvDiagnostic:
    """One result of :func:`check_env_contract`.

    ``value`` is the offending value for a type mismatch (already masked for
    sensitive keys) and ``""`` otherwise.
    """

    kind: str
    key: str
    message: str
    value: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def is_sensitive_name(name: str) -> bool:
    """Whether ``name`` looks like it holds a credential (``DB_PASSWORD``, ``API_TOKEN``, ...)."""
    return _SENSITIVE_NAME.search(name) is not None


def _split_quoted(rest: str, line_number: int) -> tuple[str, str]:
    """Split ``"value" # comment`` into the unquoted value and the comment text."""
    quote = rest[0]
    chars: list[str] = []
    index = 1
    while index < len(rest):
        char = rest[index]
        if char == "\\" and quote == '"' and index + 1 < len(rest):
            chars.append(rest[index + 1])
            index += 2
            continue
        if char == quote:
            break
        chars.append(char)
        index += 1
    else:
        raise ValueError(f"line {line_number}: unterminated quoted value")
    tail = rest[index + 1 :].strip()
    if tail and not tail.startswith("#"):
        raise ValueError(f"line {line_number}: unexpected text after quoted value")
    return "".join(chars), tail[1:]


def _split_unquoted(rest: str) -> tuple[str, str]:
    """Split ``value # comment``; a ``#`` starts a comment at the start or after whitespace."""
    for index, char in enumerate(rest):
        if char == "#" and (index == 0 or rest[index - 1].isspace()):
            return rest[:index].strip(), rest[index + 1 :]
    return rest.strip(), ""


def parse_env_example(text: str) -> dict[str, EnvSpec]:
    """Parse ``.env.example`` text into specs keyed by variable name, in file order.

    Raises:
        ValueError: On a malformed line, an unterminated quote, an unknown
            ``# type:`` annotation or a duplicate key.  Messages name the line
            number but never the value.
    """
    specs: dict[str, EnvSpec] = {}
    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export ") or line.startswith("export\t"):
            line = line[len("export") :].lstrip()
        name, separator, rest = line.partition("=")
        name = name.strip()
        if not separator or not _KEY.fullmatch(name):
            raise ValueError(f"line {line_number}: expected KEY=value")
        rest = rest.strip()
        if rest[:1] in ("'", '"'):
            default, comment = _split_quoted(rest, line_number)
        else:
            default, comment = _split_unquoted(rest)
        annotation = _TYPE_ANNOTATION.search(comment)
        value_type = annotation.group(1).lower() if annotation else None
        if value_type is not None and value_type not in TYPES:
            raise ValueError(
                f"line {line_number}: unknown type {value_type!r} for {name}; expected one of {', '.join(TYPES)}"
            )
        if name in specs:
            raise ValueError(f"line {line_number}: duplicate key {name} (first defined on line {specs[name].line})")
        specs[name] = EnvSpec(
            name=name,
            type=value_type,
            required=_OPTIONAL.search(comment) is None,
            line=line_number,
            default=default,
        )
    return specs


def _matches_type(value: str, value_type: str | None) -> bool:
    if value_type == "int":
        return _INT.fullmatch(value.strip()) is not None
    if value_type == "bool":
        return value.strip().lower() in _BOOLS
    if value_type == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return False
        return bool(parts.scheme and parts.netloc)
    if value_type == "secret":
        return value != ""
    return True


def check_env_contract(specs: Mapping[str, EnvSpec], env: Mapping[str, str]) -> list[EnvDiagnostic]:
    """Compare a candidate ``env`` mapping with parsed ``.env.example`` ``specs``.

    Returns:
        Diagnostics sorted by kind (in :data:`KINDS` order) then key.  Values
        of sensitive keys are shown as :data:`MASK`.

    Raises:
        TypeError: When a key or value of ``env`` is not a string.  The message
            names the key but never the value.
    """
    diagnostics: list[EnvDiagnostic] = []
    for key, value in env.items():
        if not isinstance(key, str):
            raise TypeError(f"environment keys must be strings, got {type(key).__name__}")
        if not isinstance(value, str):
            raise TypeError(f"environment value for {key} must be a string, got {type(value).__name__}")
        spec = specs.get(key)
        if spec is None:
            diagnostics.append(EnvDiagnostic(EXTRA_KEY, key, f"{key} is set but not documented in .env.example"))
        elif not _matches_type(value, spec.type):
            shown = MASK if spec.sensitive else value
            diagnostics.append(
                EnvDiagnostic(TYPE_MISMATCH, key, f"{key} must be of type {spec.type}, got {shown!r}", shown)
            )
    for name, spec in specs.items():
        if spec.required and name not in env:
            diagnostics.append(EnvDiagnostic(MISSING_KEY, name, f"{name} is required by .env.example but not set"))
    return sorted(diagnostics, key=lambda diagnostic: (_KIND_ORDER[diagnostic.kind], diagnostic.key))


def check_env_example(example_text: str, env: Mapping[str, str]) -> list[EnvDiagnostic]:
    """Parse ``example_text`` with :func:`parse_env_example` and check ``env`` against it."""
    return check_env_contract(parse_env_example(example_text), env)


def format_diagnostics(diagnostics: list[EnvDiagnostic]) -> str:
    """Render diagnostics one per line as ``kind: message``; ``""`` when there are none."""
    return "\n".join(f"{diagnostic.kind}: {diagnostic.message}" for diagnostic in diagnostics)
