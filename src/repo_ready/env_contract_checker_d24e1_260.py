"""Check a runtime environment mapping against a ``.env.example`` contract.

The ``.env.example`` format
---------------------------
One ``KEY=value`` assignment per line, with an optional ``export`` prefix.
Blank lines and lines starting with ``#`` are ignored.  Values may be wrapped
in single quotes (taken literally) or double quotes (``\\"``, ``\\\\`` and
``\\n`` escapes are decoded); an unquoted value ends at the first ``#`` that
starts the value or follows whitespace.  The inline comment after a value may
carry annotations:

- ``type: <name>`` with ``<name>`` one of :data:`TYPES` (default ``str``);
- the word ``optional``, which makes the key not required.

For example ``PORT=8080  # type: int`` or ``SENTRY_URL=  # type: url, optional``.
Malformed lines, unknown types and duplicate keys raise :class:`ValueError`
whose message names the line number but never the line's content.

Validation
----------
:func:`check_env_contract` compares a candidate mapping (for example
``dict(os.environ)``) with the contract and returns a :class:`ContractReport`
of diagnostics sorted by kind (:data:`KINDS` order) and then key:

- ``missing``: a required key is absent from the candidate;
- ``extra``: the candidate holds a key the contract does not document;
- ``type_mismatch``: a value does not parse as the documented type.

Masking
-------
A value is secret when its key is annotated ``type: secret`` or its name looks
sensitive (see :data:`SENSITIVE_NAME_PARTS`).  Secret values are rendered as
:data:`MASK` in every diagnostic, and any secret value embedded in another
value shown in a diagnostic is replaced with :data:`MASK` as well.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any
from urllib.parse import urlsplit

__all__ = [
    "EXTRA",
    "KINDS",
    "MASK",
    "MISSING",
    "SENSITIVE_NAME_PARTS",
    "TYPES",
    "TYPE_MISMATCH",
    "ContractReport",
    "Diagnostic",
    "EnvVarSpec",
    "check_env_contract",
    "is_sensitive_name",
    "parse_env_example",
]

#: Supported value types for ``# type:`` annotations.
TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")

#: Diagnostic kinds, in report order.
MISSING = "missing"
EXTRA = "extra"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING, EXTRA, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Replacement for secret values; fixed-width so it leaks nothing about length.
MASK = "********"

#: A key is sensitive when one of its ``_``-separated parts is in this set.
SENSITIVE_NAME_PARTS: frozenset[str] = frozenset(
    {
        "APIKEY",
        "AUTH",
        "CREDENTIAL",
        "CREDENTIALS",
        "KEY",
        "PASSPHRASE",
        "PASSWD",
        "PASSWORD",
        "PRIVATE",
        "PWD",
        "SECRET",
        "TOKEN",
    }
)

_ASSIGNMENT = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z_]+)")
_OPTIONAL_ANNOTATION = re.compile(r"\boptional\b", re.IGNORECASE)
_INT = re.compile(r"[+-]?[0-9]+")
_URL_SCHEME = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*")
_BOOLS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_ESCAPES = {'"': '"', "\\": "\\", "n": "\n"}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key of a ``.env.example`` contract."""

    name: str
    type: str = "str"
    required: bool = True
    default: str = ""

    @property
    def secret(self) -> bool:
        """Whether values of this key must be masked in diagnostics."""
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class Diagnostic:
    """One contract violation; ``message`` never contains a raw secret value."""

    kind: str
    key: str
    message: str

    def __str__(self) -> str:
        return self.message

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ContractReport:
    """The sorted diagnostics of one :func:`check_env_contract` run."""

    diagnostics: tuple[Diagnostic, ...]

    @property
    def ok(self) -> bool:
        return not self.diagnostics

    def format(self) -> str:
        """Return one diagnostic message per line."""
        return "\n".join(diagnostic.message for diagnostic in self.diagnostics)

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "diagnostics": [d.to_dict() for d in self.diagnostics]}


def is_sensitive_name(name: str) -> bool:
    """Whether ``name`` looks like it holds a secret (``API_TOKEN``, ``DB_PASSWORD``, ...)."""
    return any(part in SENSITIVE_NAME_PARTS for part in name.upper().split("_"))


def _split_quoted(rest: str, lineno: int) -> tuple[str, str]:
    """Split a quoted ``rest`` into ``(value, text after the closing quote)``."""
    quote = rest[0]
    chars: list[str] = []
    index = 1
    while index < len(rest):
        char = rest[index]
        if char == quote:
            return "".join(chars), rest[index + 1 :]
        if quote == '"' and char == "\\" and index + 1 < len(rest) and rest[index + 1] in _ESCAPES:
            chars.append(_ESCAPES[rest[index + 1]])
            index += 2
            continue
        chars.append(char)
        index += 1
    raise ValueError(f"line {lineno}: unterminated quoted value")


def _split_value(rest: str, lineno: int) -> tuple[str, str]:
    """Return ``(value, inline comment)`` for the text after ``=``."""
    rest = rest.strip()
    if rest[:1] in ("'", '"'):
        value, after = _split_quoted(rest, lineno)
        after = after.strip()
        if after and not after.startswith("#"):
            raise ValueError(f"line {lineno}: unexpected text after quoted value")
        return value, after[1:]
    if rest.startswith("#"):
        return "", rest[1:]
    match = re.search(r"\s#", rest)
    if match is None:
        return rest, ""
    return rest[: match.start()].rstrip(), rest[match.end() :]


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order.

    Raises:
        ValueError: On a malformed line, an unterminated quote, an unknown
            ``type:`` annotation or a duplicate key.
    """
    specs: dict[str, EnvVarSpec] = {}
    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _ASSIGNMENT.fullmatch(line)
        if match is None:
            raise ValueError(f"line {lineno}: expected KEY=VALUE")
        name = match.group(1)
        if name in specs:
            raise ValueError(f"line {lineno}: duplicate key {name!r}")
        value, comment = _split_value(match.group(2), lineno)
        type_match = _TYPE_ANNOTATION.search(comment)
        value_type = type_match.group(1).lower() if type_match else "str"
        if value_type not in TYPES:
            raise ValueError(f"line {lineno}: unknown type {value_type!r} for key {name!r}")
        specs[name] = EnvVarSpec(
            name=name,
            type=value_type,
            required=_OPTIONAL_ANNOTATION.search(comment) is None,
            default=value,
        )
    return specs


def _type_error(value_type: str, value: str) -> str | None:
    """Return why ``value`` is not a valid ``value_type``, or ``None`` when it is."""
    if value_type == "int" and not _INT.fullmatch(value.strip()):
        return "expected an integer"
    if value_type == "bool" and value.strip().lower() not in _BOOLS:
        return "expected a boolean (true/false, 1/0, yes/no, on/off)"
    if value_type == "url":
        parts = urlsplit(value.strip())
        if not (_URL_SCHEME.fullmatch(parts.scheme) and parts.netloc):
            return "expected an absolute URL with scheme and host"
    if value_type == "secret" and not value:
        return "expected a non-empty secret"
    return None


def _display(value: str, secret: bool, secret_values: list[str]) -> str:
    """Render ``value`` for a diagnostic, masking it or any secret inside it."""
    if secret:
        return MASK
    for raw in secret_values:
        value = value.replace(raw, MASK)
    return repr(value)


def check_env_contract(
    contract: str | Mapping[str, EnvVarSpec], candidate: Mapping[str, str]
) -> ContractReport:
    """Validate ``candidate`` against a ``.env.example`` contract.

    Args:
        contract: ``.env.example`` text or the result of :func:`parse_env_example`.
        candidate: The runtime environment to check, e.g. ``dict(os.environ)``.

    Returns:
        A :class:`ContractReport` with diagnostics sorted by kind, then key.

    Raises:
        TypeError: When a candidate key or value is not a string.
        ValueError: When ``contract`` text cannot be parsed.
    """
    specs = parse_env_example(contract) if isinstance(contract, str) else contract
    for key, value in candidate.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("candidate keys and values must be strings")

    def secret(key: str) -> bool:
        return specs[key].secret if key in specs else is_sensitive_name(key)

    # Longest first, so a secret containing another secret is masked whole.
    secret_values = sorted(
        {value for key, value in candidate.items() if value and secret(key)},
        key=lambda value: (-len(value), value),
    )
    diagnostics: list[Diagnostic] = []
    for name, spec in specs.items():
        if name not in candidate:
            if spec.required:
                message = f"missing required key {name!r} (type {spec.type})"
                diagnostics.append(Diagnostic(MISSING, name, message))
            continue
        reason = _type_error(spec.type, candidate[name])
        if reason is not None:
            shown = _display(candidate[name], spec.secret, secret_values)
            message = f"key {name!r} has invalid {spec.type} value {shown}: {reason}"
            diagnostics.append(Diagnostic(TYPE_MISMATCH, name, message))
    for key in candidate:
        if key not in specs:
            shown = _display(candidate[key], secret(key), secret_values)
            message = f"undocumented key {key!r} with value {shown} is not in .env.example"
            diagnostics.append(Diagnostic(EXTRA, key, message))
    diagnostics.sort(key=lambda d: (_KIND_ORDER[d.kind], d.key))
    return ContractReport(tuple(diagnostics))
