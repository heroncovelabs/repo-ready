"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic: :func:`parse_env_example` turns the
text of a ``.env.example`` file into :class:`EnvSpec` entries and
:func:`check_env_contract` validates a candidate mapping (for example
``os.environ``) against them, returning a :class:`ContractReport` whose
diagnostics are sorted by kind and key.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Entries are ``KEY=value`` with an optional ``export`` prefix.  Keys are
  ``[A-Za-z_][A-Za-z0-9_]*`` and must be unique.
- Values may be unquoted, ``'single quoted'`` (literal) or ``"double quoted"``
  (supporting ``\\"``, ``\\\\`` and ``\\n`` escapes).  A ``#`` inside quotes is
  part of the value; in an unquoted value a ``#`` starts a comment when it
  begins the value or follows whitespace.
- An inline comment may carry a type annotation, ``# type: int``, where the
  type is one of :data:`TYPES` (``str`` when absent), and the word
  ``optional`` to mark the key as not required.  Every other key is required.

Diagnostics
-----------
- ``missing``: a required key is absent from the candidate mapping;
- ``extra``: the candidate defines a key the contract does not document;
- ``type_mismatch``: a documented value does not parse as its declared type.

Values of ``secret``-typed keys and of keys with a sensitive name (see
:func:`is_sensitive_name`) are replaced by :data:`MASK` in every message, so
raw secrets never reach diagnostic output.  Example values from the contract
are never echoed either.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit

__all__ = [
    "EXTRA",
    "KINDS",
    "MASK",
    "MISSING",
    "TYPES",
    "TYPE_MISMATCH",
    "ContractReport",
    "Diagnostic",
    "EnvSpec",
    "check_env_contract",
    "is_sensitive_name",
    "parse_env_example",
]

#: Diagnostic kinds, in report order.
MISSING = "missing"
EXTRA = "extra"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING, EXTRA, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Supported value types for ``# type:`` annotations.
TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")

#: Replacement shown instead of a sensitive value.
MASK = "******"

_LINE = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z]+)", re.IGNORECASE)
_OPTIONAL = re.compile(r"\boptional\b", re.IGNORECASE)
_SENSITIVE_PARTS = frozenset(
    {"SECRET", "TOKEN", "PASSWORD", "PASSWD", "PWD", "PASS", "KEY", "CREDENTIAL",
     "CREDENTIALS", "AUTH", "PRIVATE", "SALT", "SIGNATURE", "COOKIE", "SESSION"}
)
#: Substrings that mark a name sensitive even without ``_`` separators (``APIKEY``).
_SENSITIVE_SUBSTRINGS = ("SECRET", "TOKEN", "PASSWORD", "APIKEY", "PRIVATEKEY")
_INT = re.compile(r"^[+-]?\d+$")
_BOOLS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n"}


@dataclass(frozen=True)
class EnvSpec:
    """One documented key of a ``.env.example`` file.

    ``example`` holds the documented value; it is excluded from ``repr`` so the
    spec can be printed without leaking it.
    """

    name: str
    type: str = "str"
    required: bool = True
    line: int = 0
    example: str = field(default="", repr=False)

    @property
    def sensitive(self) -> bool:
        """Whether values of this key must be masked."""
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class Diagnostic:
    """One contract violation; ``message`` never holds a sensitive value."""

    kind: str
    key: str
    message: str


@dataclass(frozen=True)
class ContractReport:
    """Result of :func:`check_env_contract`, with diagnostics in report order."""

    diagnostics: tuple[Diagnostic, ...]

    @property
    def ok(self) -> bool:
        return not self.diagnostics

    def render(self) -> str:
        """Return the diagnostics as ``kind: message`` lines."""
        if self.ok:
            return "env contract satisfied"
        return "\n".join(f"{item.kind}: {item.message}" for item in self.diagnostics)


def is_sensitive_name(name: str) -> bool:
    """Whether ``name`` looks like it holds a secret (``API_KEY``, ``DB_PASSWORD`` ...)."""
    upper = name.upper()
    if any(part in _SENSITIVE_PARTS for part in upper.split("_")):
        return True
    compact = upper.replace("_", "")
    return any(marker in compact for marker in _SENSITIVE_SUBSTRINGS)


def _parse_quoted(raw: str, line_no: int) -> tuple[str, str]:
    """Split a quoted ``raw`` value into ``(value, rest_after_closing_quote)``."""
    quote = raw[0]
    chars: list[str] = []
    index = 1
    while index < len(raw):
        char = raw[index]
        if quote == '"' and char == "\\" and index + 1 < len(raw):
            chars.append(_ESCAPES.get(raw[index + 1], "\\" + raw[index + 1]))
            index += 2
            continue
        if char == quote:
            return "".join(chars), raw[index + 1 :]
        chars.append(char)
        index += 1
    raise ValueError(f"line {line_no}: unterminated quoted value")


def _split_value(raw: str, line_no: int) -> tuple[str, str]:
    """Return ``(value, comment)`` for the text after ``=``."""
    if raw[:1] in ("'", '"'):
        value, rest = _parse_quoted(raw, line_no)
        rest = rest.strip()
        if rest and not rest.startswith("#"):
            raise ValueError(f"line {line_no}: unexpected text after quoted value")
        return value, rest[1:]
    match = re.search(r"(?:^|\s)#", raw)
    if match is None:
        return raw.strip(), ""
    return raw[: match.start()].strip(), raw[match.end() :]


def parse_env_example(text: str) -> list[EnvSpec]:
    """Parse ``.env.example`` text into specs, in file order.

    Raises:
        ValueError: On a malformed line, an unterminated quote, a duplicate
            key or an unknown type annotation.  Messages name the line number
            but never its value.
    """
    specs: list[EnvSpec] = []
    seen: set[str] = set()
    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE.match(stripped)
        if match is None:
            raise ValueError(f"line {line_no}: expected KEY=value")
        name, raw = match.groups()
        if name in seen:
            raise ValueError(f"line {line_no}: duplicate key {name!r}")
        seen.add(name)
        value, comment = _split_value(raw, line_no)
        type_match = _TYPE_ANNOTATION.search(comment)
        value_type = type_match.group(1).lower() if type_match else "str"
        if value_type not in TYPES:
            raise ValueError(f"line {line_no}: unknown type {value_type!r} for {name!r}")
        specs.append(
            EnvSpec(
                name=name,
                type=value_type,
                required=_OPTIONAL.search(comment) is None,
                line=line_no,
                example=value,
            )
        )
    return specs


def _valid(value_type: str, value: str) -> bool:
    if value_type == "int":
        return bool(_INT.match(value.strip()))
    if value_type == "bool":
        return value.strip().lower() in _BOOLS
    if value_type == "url":
        parts = urlsplit(value.strip())
        return bool(parts.scheme and parts.netloc)
    if value_type == "secret":
        return bool(value)
    return True


def _display(spec: EnvSpec, value: str) -> str:
    return MASK if spec.sensitive else repr(value)


def check_env_contract(
    contract: str | Iterable[EnvSpec], env: Mapping[str, str]
) -> ContractReport:
    """Validate ``env`` against ``contract``.

    Args:
        contract: ``.env.example`` text or specs from :func:`parse_env_example`.
        env: The candidate mapping, such as ``os.environ``.

    Returns:
        A :class:`ContractReport` with diagnostics sorted by kind in
        :data:`KINDS` order, then key.
    """
    specs = parse_env_example(contract) if isinstance(contract, str) else list(contract)
    documented = {spec.name: spec for spec in specs}
    diagnostics: list[Diagnostic] = []
    for spec in specs:
        if spec.name not in env:
            if spec.required:
                diagnostics.append(
                    Diagnostic(MISSING, spec.name, f"{spec.name} is required but not set")
                )
            continue
        value = env[spec.name]
        if not _valid(spec.type, value):
            diagnostics.append(
                Diagnostic(
                    TYPE_MISMATCH,
                    spec.name,
                    f"{spec.name} expected {spec.type}, got {_display(spec, value)}",
                )
            )
    for name in env:
        if name not in documented:
            diagnostics.append(
                Diagnostic(EXTRA, name, f"{name} is set but not documented in .env.example")
            )
    diagnostics.sort(key=lambda item: (_KIND_ORDER[item.kind], item.key))
    return ContractReport(tuple(diagnostics))
