"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into :class:`EnvVarSpec` records and
:func:`check_env_contract` validates a candidate mapping (for example
``os.environ``) against them, returning a :class:`ContractReport`.

The template
------------
Blank lines and full-line ``#`` comments are skipped.  Other lines read
``KEY=VALUE``, optionally prefixed with ``export``.  Values may be single or
double quoted; an unquoted value ends at a `` #`` inline comment.  An inline
comment may carry a type annotation and an ``optional`` marker::

    PORT=8000            # type: int
    DEBUG=false          # type: bool, optional
    DATABASE_URL="postgres://localhost/app"  # type: url
    API_TOKEN=           # type: secret

Types are ``str`` (the default), ``int``, ``bool``, ``url`` and ``secret``.
Every key is required unless marked ``optional``.  Malformed lines, unknown
types and duplicate keys raise :class:`ValueError`; the message names the line
number but never quotes the line, which may hold a pasted secret.

Diagnostics
-----------
Each :class:`Diagnostic` has a ``kind`` (one of :data:`KINDS`), the ``key``
concerned and a ``message``.  Values of ``secret``-typed keys and of keys with
a sensitive-looking name (see :func:`is_sensitive_name`) are replaced by
:data:`MASK` before any message is built, so raw secrets never appear in
diagnostic output.  Diagnostics are sorted by kind in :data:`KINDS` order,
then by key.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from urllib.parse import urlsplit

__all__ = [
    "KINDS",
    "MASK",
    "TYPES",
    "ContractReport",
    "Diagnostic",
    "EnvVarSpec",
    "check_env_contract",
    "is_sensitive_name",
    "mask_value",
    "parse_env_example",
]

#: Supported annotated types.
TYPES = ("str", "int", "bool", "url", "secret")

#: Diagnostic kinds, in report order.
KINDS = ("missing", "type_mismatch", "extra")

#: Replacement text for every masked value.
MASK = "***"

_LINE_RE = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$")
_TYPE_RE = re.compile(r"\btype\s*:\s*([A-Za-z]+)")
_OPTIONAL_RE = re.compile(r"\boptional\b", re.IGNORECASE)
_INT_RE = re.compile(r"^[+-]?\d+$")
_BOOL_VALUES = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})
_SENSITIVE_RE = re.compile(
    r"(SECRET|PASSWORD|PASSWD|PWD|TOKEN|API_?KEY|PRIVATE_?KEY|ACCESS_?KEY"
    r"|CREDENTIALS?|AUTH|SESSION_?KEY|SALT)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class EnvVarSpec:
    """One documented variable from a ``.env.example`` file."""

    name: str
    type: str = "str"
    required: bool = True
    line: int = 0
    #: Value given in the template; hidden from ``repr`` as it may be a secret.
    example: str = field(default="", repr=False)

    @property
    def sensitive(self) -> bool:
        """Whether values of this variable must be masked."""
        return self.type == "secret" or is_sensitive_name(self.name)


@dataclass(frozen=True)
class Diagnostic:
    """A single contract violation; ``message`` holds no raw secret."""

    kind: str
    key: str
    message: str

    def __str__(self) -> str:
        return f"[{self.kind}] {self.key}: {self.message}"


@dataclass(frozen=True)
class ContractReport:
    """Sorted diagnostics produced by :func:`check_env_contract`."""

    diagnostics: tuple[Diagnostic, ...]

    @property
    def ok(self) -> bool:
        return not self.diagnostics

    def format(self) -> str:
        """Render the report as text, one diagnostic per line."""
        if self.ok:
            return "env contract OK"
        return "\n".join(str(diagnostic) for diagnostic in self.diagnostics)


def is_sensitive_name(name: str) -> bool:
    """Return whether ``name`` looks like it holds a credential."""
    return _SENSITIVE_RE.search(name) is not None


def mask_value(value: str, sensitive: bool) -> str:
    """Return a printable form of ``value``, or :data:`MASK` if sensitive."""
    return MASK if sensitive else repr(value)


def _split_value(raw: str, line_no: int) -> tuple[str, str]:
    """Split the right-hand side of an assignment into (value, comment)."""
    if raw[:1] in ("'", '"'):
        quote = raw[0]
        end = raw.find(quote, 1)
        if end == -1:
            raise ValueError(f"line {line_no}: unterminated quoted value")
        rest = raw[end + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise ValueError(f"line {line_no}: unexpected text after quoted value")
        return raw[1:end], rest[1:].strip()
    if raw.startswith("#"):
        return "", raw[1:].strip()
    value, sep, comment = raw.partition(" #")
    return value.strip(), comment.strip() if sep else ""


def parse_env_example(text: str) -> dict[str, EnvVarSpec]:
    """Parse ``.env.example`` text into specs keyed by variable name."""
    specs: dict[str, EnvVarSpec] = {}
    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _LINE_RE.match(stripped)
        if match is None:
            raise ValueError(f"line {line_no}: expected KEY=VALUE")
        name, raw = match.groups()
        if name in specs:
            raise ValueError(f"line {line_no}: duplicate key {name}")
        example, comment = _split_value(raw.strip(), line_no)
        type_match = _TYPE_RE.search(comment)
        var_type = type_match.group(1).lower() if type_match else "str"
        if var_type not in TYPES:
            raise ValueError(f"line {line_no}: unknown type {var_type!r} for {name}")
        required = _OPTIONAL_RE.search(comment) is None
        specs[name] = EnvVarSpec(name, var_type, required, line_no, example)
    return specs


def _matches_type(value: str, var_type: str) -> bool:
    if var_type == "int":
        return _INT_RE.match(value) is not None
    if var_type == "bool":
        return value.lower() in _BOOL_VALUES
    if var_type == "url":
        parts = urlsplit(value)
        return bool(parts.scheme and parts.netloc)
    return True


def check_env_contract(
    specs: Mapping[str, EnvVarSpec], candidate: Mapping[str, str]
) -> ContractReport:
    """Validate ``candidate`` against ``specs`` and return a sorted report."""
    diagnostics: list[Diagnostic] = []
    for name, spec in specs.items():
        if name not in candidate:
            if spec.required:
                diagnostics.append(
                    Diagnostic("missing", name, "required key is not set")
                )
            continue
        value = candidate[name]
        if not _matches_type(value, spec.type):
            shown = mask_value(value, spec.sensitive)
            diagnostics.append(
                Diagnostic(
                    "type_mismatch", name, f"expected {spec.type}, got {shown}"
                )
            )
    for name in candidate:
        if name not in specs:
            shown = mask_value(candidate[name], is_sensitive_name(name))
            diagnostics.append(
                Diagnostic("extra", name, f"undocumented key (value {shown})")
            )
    diagnostics.sort(key=lambda d: (KINDS.index(d.kind), d.key))
    return ContractReport(tuple(diagnostics))
