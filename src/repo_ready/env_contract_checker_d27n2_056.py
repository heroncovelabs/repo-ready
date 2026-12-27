"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into :class:`EnvVarSpec` records, and
:func:`check_env_contract` validates a candidate mapping (for example
``dict(os.environ)``) against them, returning an :class:`EnvContractResult`.

The template
------------
Blank lines and ``#`` comment lines are skipped.  Other lines read
``KEY=VALUE``, optionally prefixed with ``export``.  Values may be single or
double quoted (double quotes understand ``\\"``, ``\\\\`` and ``\\n``); an
unquoted value ends at whitespace followed by ``#``.  The inline comment after
a value may carry annotations:

- ``type: <name>`` where ``<name>`` is one of :data:`TYPES` (default
  ``"string"``);
- ``optional``: the key may be absent from the candidate.

For example ``PORT=8000  # type: int, optional``.  Malformed lines, unknown
types and duplicate keys raise :class:`ValueError` naming the line number only.

Diagnostics
-----------
Each :class:`Diagnostic` has a ``kind`` (one of :data:`KINDS`), the ``key``
concerned and a ``message``.  Diagnostics are sorted by kind in :data:`KINDS`
order, then key.  Values of ``secret``-typed keys and of keys whose name looks
sensitive (see :func:`is_sensitive_name`) are replaced by :data:`MASK`, so raw
secret values never reach a diagnostic, its message or the formatted report.
Values of undocumented keys are never quoted.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit

TYPES = ("string", "int", "bool", "url", "secret")
KINDS = ("missing", "extra", "type_mismatch")
MASK = "***"

_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z_]+)", re.IGNORECASE)
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?\d+\Z")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_TOKENS = frozenset(
    {
        "AUTH",
        "CREDENTIAL",
        "CREDENTIALS",
        "KEY",
        "PASS",
        "PASSWD",
        "PASSWORD",
        "PRIVATE",
        "PWD",
        "SECRET",
        "TOKEN",
    }
)
_SENSITIVE_COMPOUNDS = ("APIKEY", "PASSWORD", "PASSWD", "SECRET", "TOKEN")
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n"}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key from a ``.env.example`` file.

    ``default`` is the unquoted example value; it is left out of ``repr`` so
    a secret pasted into the template is not echoed.
    """

    name: str
    type: str = "string"
    required: bool = True
    line: int = 0
    default: str = field(default="", repr=False)

    @property
    def sensitive(self) -> bool:
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class Diagnostic:
    kind: str
    key: str
    message: str

    def format(self) -> str:
        return f"{self.kind}: {self.key}: {self.message}"


@dataclass(frozen=True)
class EnvContractResult:
    diagnostics: tuple[Diagnostic, ...]

    @property
    def ok(self) -> bool:
        return not self.diagnostics

    def format(self) -> str:
        if self.ok:
            return "env contract OK"
        return "\n".join(diagnostic.format() for diagnostic in self.diagnostics)


def is_sensitive_name(name: str) -> bool:
    """Return whether ``name`` looks like it holds a credential."""
    upper = name.upper()
    if any(token in _SENSITIVE_TOKENS for token in upper.split("_")):
        return True
    return any(compound in upper for compound in _SENSITIVE_COMPOUNDS)


def mask_value(spec: EnvVarSpec, value: str) -> str:
    """Render ``value`` for a diagnostic, masking it when ``spec`` is sensitive."""
    return MASK if spec.sensitive else repr(value)


def parse_env_example(text: str) -> tuple[EnvVarSpec, ...]:
    """Parse ``.env.example`` text into specs, in file order."""
    specs: list[EnvVarSpec] = []
    seen: set[str] = set()
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export ") or line.startswith("export\t"):
            line = line[len("export") :].lstrip()
        key, sep, rest = line.partition("=")
        key = key.strip()
        if not sep or not _KEY_RE.match(key):
            raise ValueError(f"line {number}: expected KEY=VALUE")
        if key in seen:
            raise ValueError(f"line {number}: duplicate key {key}")
        seen.add(key)
        default, comment = _split_value(rest, number)
        type_name, required = _parse_annotations(comment, number)
        specs.append(EnvVarSpec(key, type_name, required, number, default))
    return tuple(specs)


def check_env_contract(
    example: str | tuple[EnvVarSpec, ...] | list[EnvVarSpec],
    candidate: Mapping[str, str],
) -> EnvContractResult:
    """Validate ``candidate`` against ``example`` text or parsed specs."""
    specs = parse_env_example(example) if isinstance(example, str) else tuple(example)
    documented = {spec.name: spec for spec in specs}
    diagnostics: list[Diagnostic] = []
    for spec in specs:
        if spec.name not in candidate:
            if spec.required:
                diagnostics.append(
                    Diagnostic("missing", spec.name, "required key is not set")
                )
            continue
        value = candidate[spec.name]
        if not _matches_type(spec.type, value):
            diagnostics.append(
                Diagnostic(
                    "type_mismatch",
                    spec.name,
                    f"expected {spec.type}, got {mask_value(spec, value)}",
                )
            )
    for key in candidate:
        if key not in documented:
            diagnostics.append(
                Diagnostic("extra", key, "key is not documented in .env.example")
            )
    diagnostics.sort(key=lambda d: (KINDS.index(d.kind), d.key))
    return EnvContractResult(tuple(diagnostics))


def _split_value(rest: str, number: int) -> tuple[str, str]:
    """Split ``rest`` into the unquoted value and its inline comment."""
    if rest.lstrip()[:1] in ("'", '"'):
        rest = rest.strip()
        quote = rest[0]
        chars: list[str] = []
        index = 1
        while index < len(rest) and rest[index] != quote:
            char = rest[index]
            escaped = rest[index + 1 : index + 2]
            if quote == '"' and char == "\\" and escaped in _ESCAPES:
                char = _ESCAPES[escaped]
                index += 1
            chars.append(char)
            index += 1
        if index >= len(rest):
            raise ValueError(f"line {number}: unterminated quoted value")
        trailing = rest[index + 1 :].strip()
        if trailing and not trailing.startswith("#"):
            raise ValueError(f"line {number}: unexpected text after quoted value")
        return "".join(chars), trailing[1:]
    match = re.search(r"\s#", rest)
    if match:
        return rest[: match.start()].strip(), rest[match.end() :]
    return rest.strip(), ""


def _parse_annotations(comment: str, number: int) -> tuple[str, bool]:
    type_name = "string"
    match = _TYPE_RE.search(comment)
    if match:
        type_name = match.group(1).lower()
        if type_name not in TYPES:
            raise ValueError(f"line {number}: unknown type {match.group(1)!r}")
    return type_name, not _OPTIONAL_RE.search(comment)


def _matches_type(type_name: str, value: str) -> bool:
    if type_name == "int":
        return bool(_INT_RE.match(value.strip()))
    if type_name == "bool":
        return value.strip().lower() in _BOOL_VALUES
    if type_name == "url":
        try:
            parts = urlsplit(value.strip())
        except ValueError:
            return False
        return bool(parts.scheme and parts.netloc)
    if type_name == "secret":
        return bool(value)
    return True
