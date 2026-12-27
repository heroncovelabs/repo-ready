"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into an ordered mapping of :class:`EnvKeySpec`
records, and :func:`check_env_contract` validates a candidate mapping (for
example ``os.environ``) against them, returning an :class:`EnvContractReport`.

The template
------------
Blank lines and full-line ``#`` comments are skipped.  Other lines must read
``KEY=VALUE``, optionally prefixed with ``export``.  Values may be single or
double quoted; an unquoted value ends at a ``#`` preceded by whitespace.  The
trailing comment may carry annotations:

- ``type: NAME`` where ``NAME`` is one of :data:`TYPES` (default ``string``);
- the word ``optional``, marking the key as not required.

For example ``PORT=8080  # type: int`` or ``DEBUG=false # type: bool, optional``.
Malformed lines, unknown types and duplicate keys raise :class:`ValueError`.

Diagnostics
-----------
Each :class:`EnvDiagnostic` has a ``kind`` (one of :data:`KINDS`), the ``key``
concerned and a ``message``.  Diagnostics are sorted by kind, then key.  Values
of keys annotated ``secret`` or whose names look sensitive (see
:data:`SENSITIVE_MARKERS`) are always rendered as :data:`MASK`, so raw secrets
never appear in messages, ``repr`` output or :meth:`EnvContractReport.format`.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit

__all__ = [
    "EXTRA",
    "KINDS",
    "MASK",
    "MISSING",
    "SENSITIVE_MARKERS",
    "TYPE_MISMATCH",
    "TYPES",
    "EnvContractReport",
    "EnvDiagnostic",
    "EnvKeySpec",
    "check_env_contract",
    "is_sensitive",
    "mask_value",
    "parse_env_example",
]

#: Supported annotated types.
TYPES: tuple[str, ...] = ("string", "int", "bool", "url", "secret")

#: Diagnostic kinds, in report order.
MISSING = "missing"
TYPE_MISMATCH = "type_mismatch"
EXTRA = "extra"
KINDS: tuple[str, ...] = (MISSING, TYPE_MISMATCH, EXTRA)
_KIND_ORDER = {kind: index for index, kind in enumerate(KINDS)}

#: Replacement shown instead of any sensitive value.
MASK = "****"

#: Upper-cased name fragments that mark a key as sensitive.
SENSITIVE_MARKERS: tuple[str, ...] = (
    "SECRET",
    "PASSWORD",
    "PASSWD",
    "TOKEN",
    "_KEY",
    "APIKEY",
    "PRIVATE",
    "CREDENTIAL",
    "AUTH",
    "SESSION",
    "COOKIE",
    "SALT",
    "DSN",
)

_BOM = "\N{ZERO WIDTH NO-BREAK SPACE}"
_LINE_RE = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z_]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_INT_RE = re.compile(r"[+-]?\d+")
_BOOLEANS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})


@dataclass(frozen=True)
class EnvKeySpec:
    """One documented key; ``example`` is hidden from ``repr``."""

    name: str
    type: str = "string"
    required: bool = True
    line: int = 0
    example: str = field(default="", repr=False)

    @property
    def sensitive(self) -> bool:
        """Return ``True`` when values of this key must be masked."""
        return self.type == "secret" or is_sensitive(self.name)


@dataclass(frozen=True)
class EnvDiagnostic:
    """One contract violation; ``message`` never holds a raw sensitive value."""

    kind: str
    key: str
    message: str


@dataclass(frozen=True)
class EnvContractReport:
    """Result of :func:`check_env_contract`."""

    diagnostics: tuple[EnvDiagnostic, ...]

    @property
    def ok(self) -> bool:
        """Return ``True`` when there are no diagnostics."""
        return not self.diagnostics

    def format(self) -> str:
        """Render one ``kind: message`` line per diagnostic."""
        return "\n".join(f"{diagnostic.kind}: {diagnostic.message}" for diagnostic in self.diagnostics)


def is_sensitive(name: str) -> bool:
    """Return ``True`` when ``name`` looks like it holds a secret."""
    upper = name.upper()
    return any(marker in upper for marker in SENSITIVE_MARKERS)


def mask_value(value: str, sensitive: bool) -> str:
    """Return ``value`` quoted for display, or :data:`MASK` when sensitive."""
    return MASK if sensitive else repr(value)


def _split_value(raw: str) -> tuple[str, str] | None:
    """Return ``(value, comment)``, or ``None`` when quoting is malformed."""
    if raw[:1] in ("'", '"'):
        end = raw.find(raw[0], 1)
        if end == -1:
            return None
        rest = raw[end + 1 :].strip()
        if rest and not rest.startswith("#"):
            return None
        return raw[1:end], rest[1:]
    match = re.search(r"(?:^|\s)#", raw)
    if match is None:
        return raw.strip(), ""
    return raw[: match.start()].strip(), raw[match.end() :]


def parse_env_example(text: str) -> dict[str, EnvKeySpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order."""
    if not isinstance(text, str):
        raise TypeError(f"text must be a string, got {type(text).__name__}")
    specs: dict[str, EnvKeySpec] = {}
    for number, line in enumerate(text.removeprefix(_BOM).splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE_RE.fullmatch(stripped)
        parts = _split_value(match.group(2)) if match else None
        if match is None or parts is None:
            raise ValueError(f"line {number} is not a KEY=VALUE assignment")
        name = match.group(1)
        if name in specs:
            raise ValueError(f"{name} is defined again on line {number}; first defined on line {specs[name].line}")
        value, comment = parts
        type_match = _TYPE_RE.search(comment)
        var_type = type_match.group(1).lower() if type_match else "string"
        if var_type not in TYPES:
            raise ValueError(f"unknown type for {name} on line {number}: {var_type!r}")
        required = _OPTIONAL_RE.search(comment) is None
        specs[name] = EnvKeySpec(name, var_type, required, number, value)
    return specs


def _matches_type(value: str, var_type: str) -> bool:
    if var_type == "int":
        return bool(_INT_RE.fullmatch(value.strip()))
    if var_type == "bool":
        return value.strip().lower() in _BOOLEANS
    if var_type == "url":
        parts = urlsplit(value.strip())
        return bool(parts.scheme and parts.netloc)
    if var_type == "secret":
        return bool(value)
    return True


def check_env_contract(specs: Mapping[str, EnvKeySpec], env: Mapping[str, str]) -> EnvContractReport:
    """Validate ``env`` against ``specs``; see the module docstring."""
    diagnostics: list[EnvDiagnostic] = []
    for name, spec in specs.items():
        if name not in env:
            if spec.required:
                diagnostics.append(EnvDiagnostic(MISSING, name, f"{name} is required but not set"))
            continue
        value = env[name]
        if not _matches_type(value, spec.type):
            shown = mask_value(value, spec.sensitive)
            diagnostics.append(
                EnvDiagnostic(TYPE_MISMATCH, name, f"{name} expected {spec.type}, got {shown}")
            )
    for name in env:
        if name not in specs:
            shown = mask_value(env[name], is_sensitive(name))
            diagnostics.append(
                EnvDiagnostic(EXTRA, name, f"{name} is set to {shown} but not documented in .env.example")
            )
    diagnostics.sort(key=lambda diagnostic: (_KIND_ORDER[diagnostic.kind], diagnostic.key))
    return EnvContractReport(tuple(diagnostics))
