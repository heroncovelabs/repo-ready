"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into an ordered mapping of :class:`EnvVarSpec`,
and :func:`check_env_contract` validates a candidate mapping (for example
``os.environ``) against it, returning an :class:`EnvContractReport`.

The ``.env.example`` format
---------------------------
- Blank lines and lines starting with ``#`` are ignored.
- Each entry is ``KEY=value``, optionally prefixed with ``export``.
- Values may be unquoted (ending at the first `` #``), double-quoted (with
  ``\\"``, ``\\\\``, ``\\n`` and ``\\t`` escapes) or single-quoted (literal).
- An inline comment after the value may carry ``type: <name>`` where name is
  one of :data:`TYPES` (default ``str``), and the word ``optional`` to mark the
  key as not required.  Every other documented key is required.

Malformed lines, duplicate keys and unknown types raise :class:`ValueError`;
error messages name the line number and key but never the value.

Diagnostics
-----------
A diagnostic is one of :data:`KINDS`: a required key missing from the
candidate, a candidate key the contract does not document, or a value that does
not match its declared type.  Diagnostics are sorted by kind, then key.  Values
of ``secret``-typed keys and of keys with sensitive names (see
:func:`is_sensitive_name`) are always rendered as :data:`MASK`, and credentials
embedded in URLs are masked too, so raw secrets never reach diagnostic output.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from urllib.parse import urlparse

__all__ = [
    "EXTRA",
    "KINDS",
    "MASK",
    "MISSING",
    "TYPES",
    "TYPE_MISMATCH",
    "EnvContractReport",
    "EnvDiagnostic",
    "EnvVarSpec",
    "check_env_contract",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
]

#: Diagnostic kinds, in report order.
MISSING = "missing"
EXTRA = "extra"
TYPE_MISMATCH = "type_mismatch"
KINDS: tuple[str, ...] = (MISSING, EXTRA, TYPE_MISMATCH)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Value types an inline ``# type:`` annotation may declare.
TYPES: tuple[str, ...] = ("str", "int", "bool", "url", "secret")

#: Replacement shown for every masked value; constant so lengths never leak.
MASK = "****"

_SENSITIVE_TOKENS = frozenset(
    {
        "AUTH",
        "APIKEY",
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
        "TOKEN",
    }
)
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_INT_RE = re.compile(r"[+-]?\d+")
_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
#: ``scheme:`` (any slashes) followed by ``user:password@``, even in malformed URLs.
_URL_USERINFO_RE = re.compile(r"([A-Za-z][A-Za-z0-9+.-]*:/*)[^/@\s]+@")
_ESCAPES = {"n": "\n", "t": "\t", '"': '"', "\\": "\\"}


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented key of a ``.env.example`` file.

    ``default`` is the example value; it is excluded from ``repr`` because it
    may hold a placeholder secret.
    """

    name: str
    type: str = "str"
    required: bool = True
    line: int = 0
    default: str = field(default="", repr=False)

    @property
    def sensitive(self) -> bool:
        """Whether values of this key must be masked in diagnostics."""
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class EnvDiagnostic:
    """One contract violation; ``message`` never contains a raw sensitive value."""

    kind: str
    key: str
    message: str

    def __str__(self) -> str:
        return f"{self.kind}: {self.message}"


@dataclass(frozen=True)
class EnvContractReport:
    """Sorted diagnostics from :func:`check_env_contract`."""

    diagnostics: tuple[EnvDiagnostic, ...]

    @property
    def ok(self) -> bool:
        return not self.diagnostics

    def keys(self, kind: str) -> tuple[str, ...]:
        """Keys with a diagnostic of ``kind``, in report order."""
        return tuple(diag.key for diag in self.diagnostics if diag.kind == kind)

    def format(self) -> str:
        """Render the report as plain text, one diagnostic per line."""
        if self.ok:
            return "env contract satisfied"
        return "\n".join(str(diag) for diag in self.diagnostics)


def is_sensitive_name(name: str) -> bool:
    """Whether ``name`` looks like it holds a secret (``DB_PASSWORD``, ``API_KEY``...)."""
    tokens = re.split(r"[^A-Z0-9]+", name.upper())
    return any(token in _SENSITIVE_TOKENS for token in tokens)


def mask_value(name: str, value: str, spec: EnvVarSpec | None = None) -> str:
    """Return ``value`` as safe to display: :data:`MASK` for sensitive keys.

    Non-sensitive values are returned with any URL credentials masked.
    """
    if (spec is not None and spec.sensitive) or is_sensitive_name(name):
        return MASK
    return _URL_USERINFO_RE.sub(rf"\g<1>{MASK}@", value)


def _parse_double_quoted(rest: str, line_no: int, key: str) -> tuple[str, str]:
    chars: list[str] = []
    index = 1
    while index < len(rest):
        char = rest[index]
        if char == "\\" and index + 1 < len(rest):
            nxt = rest[index + 1]
            chars.append(_ESCAPES.get(nxt, "\\" + nxt))
            index += 2
            continue
        if char == '"':
            return "".join(chars), rest[index + 1 :]
        chars.append(char)
        index += 1
    raise ValueError(f"line {line_no}: unterminated double-quoted value for {key!r}")


def _parse_value(rest: str, line_no: int, key: str) -> tuple[str, str]:
    """Split the text after ``=`` into ``(value, inline_comment)``."""
    rest = rest.lstrip()
    if rest.startswith('"'):
        value, tail = _parse_double_quoted(rest, line_no, key)
    elif rest.startswith("'"):
        close = rest.find("'", 1)
        if close < 0:
            raise ValueError(f"line {line_no}: unterminated single-quoted value for {key!r}")
        value, tail = rest[1:close], rest[close + 1 :]
    else:
        match = re.search(r"(?:^|\s)#", rest)
        cut = match.start() if match else len(rest)
        return rest[:cut].strip(), rest[cut:].strip().lstrip("#")
    tail = tail.strip()
    if tail and not tail.startswith("#"):
        raise ValueError(f"line {line_no}: unexpected text after quoted value for {key!r}")
    return value, tail[1:]


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order.

    Raises:
        ValueError: On a malformed line, a duplicate key or an unknown type.
    """
    specs: dict[str, EnvVarSpec] = {}
    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, sep, rest = line.partition("=")
        key = key.strip()
        if not sep or not _KEY_RE.fullmatch(key):
            raise ValueError(f"line {line_no}: expected KEY=value")
        if key in specs:
            raise ValueError(f"line {line_no}: duplicate key {key!r}")
        value, comment = _parse_value(rest, line_no, key)
        type_match = _TYPE_RE.search(comment)
        var_type = type_match.group(1).lower() if type_match else "str"
        if var_type not in TYPES:
            raise ValueError(f"line {line_no}: unknown type {var_type!r} for {key!r}")
        specs[key] = EnvVarSpec(
            name=key,
            type=var_type,
            required=not _OPTIONAL_RE.search(comment),
            line=line_no,
            default=value,
        )
    return specs


def _type_error(spec: EnvVarSpec, value: str) -> str | None:
    """Return why ``value`` does not match ``spec.type``, or ``None`` if it does."""
    if spec.type == "int" and not _INT_RE.fullmatch(value.strip()):
        return "expected an integer"
    if spec.type == "bool" and value.strip().lower() not in _BOOL_VALUES:
        return "expected a boolean (true/false, 1/0, yes/no, on/off)"
    if spec.type == "url":
        parsed = urlparse(value.strip())
        if not (parsed.scheme and parsed.netloc):
            return "expected a URL with scheme and host"
    if spec.type == "secret" and not value:
        return "expected a non-empty secret"
    return None


def check_env_contract(
    specs: Mapping[str, EnvVarSpec] | str, candidate: Mapping[str, str]
) -> EnvContractReport:
    """Validate ``candidate`` against ``specs`` (or raw ``.env.example`` text).

    Raises:
        TypeError: When a candidate key or value is not a string.
        ValueError: When ``specs`` is text that fails to parse.
    """
    if isinstance(specs, str):
        specs = parse_env_example(specs)
    for key, value in candidate.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise TypeError("candidate keys and values must be strings")

    diagnostics: list[EnvDiagnostic] = []
    for name, spec in specs.items():
        if name not in candidate:
            if spec.required:
                diagnostics.append(
                    EnvDiagnostic(MISSING, name, f"{name} is required but not set")
                )
            continue
        value = candidate[name]
        reason = _type_error(spec, value)
        if reason is not None:
            shown = mask_value(name, value, spec)
            diagnostics.append(
                EnvDiagnostic(
                    TYPE_MISMATCH,
                    name,
                    f"{name} has type {spec.type}: {reason}, got {shown!r}",
                )
            )
    for name in candidate:
        if name not in specs:
            diagnostics.append(
                EnvDiagnostic(EXTRA, name, f"{name} is set but not documented in .env.example")
            )
    diagnostics.sort(key=lambda diag: (_KIND_ORDER[diag.kind], diag.key))
    return EnvContractReport(tuple(diagnostics))
