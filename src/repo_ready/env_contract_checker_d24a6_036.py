"""Check a runtime environment mapping against a ``.env.example`` contract.

Pure standard library and deterministic.  :func:`parse_env_example` turns the
text of a ``.env.example`` file into an ordered mapping of :class:`EnvSpec`,
and :func:`check_env_contract` compares a candidate mapping (for example
``os.environ``) with it, returning a sorted list of :class:`Diagnostic`:

- ``missing``: a required documented key is absent from the candidate;
- ``extra``: the candidate sets a key the example does not document;
- ``type_mismatch``: a value does not match the key's annotated type.

The ``.env.example`` format
---------------------------
One ``KEY=VALUE`` assignment per line, optionally prefixed with ``export``.
Blank lines and lines starting with ``#`` are ignored.  Values may be wrapped
in single or double quotes; an unquoted value ends at the first ``#`` that
starts it or follows whitespace.  The trailing comment may carry annotations::

    PORT=8000            # type: int
    DEBUG=false          # type: bool, optional
    API_TOKEN="changeme" # type: secret

Supported types are ``int``, ``bool``, ``url`` and ``secret`` (any non-empty
string); keys without a type accept any string.  Every documented key is
required unless its comment contains the word ``optional``.  Malformed lines and unknown types raise
:class:`ValueError` naming the line number.

Masking
-------
Diagnostics never carry a raw value of a ``secret``-typed key or of a key
whose name looks sensitive (``PASSWORD``, ``TOKEN``, ``SECRET``, ``API_KEY``
...): such values are replaced with :data:`MASK` before a diagnostic is built.
Extra keys are reported by name only.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Tuple
from urllib.parse import urlsplit

MASK = "********"
SUPPORTED_TYPES = ("int", "bool", "url", "secret")

_ASSIGNMENT = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$")
_TYPE_ANNOTATION = re.compile(r"\btype\s*:\s*([A-Za-z_]+)")
_OPTIONAL = re.compile(r"\boptional\b", re.IGNORECASE)
_SENSITIVE_NAME = re.compile(
    r"SECRET|PASSWORD|PASSWD|PWD|TOKEN|API_?KEY|PRIVATE_?KEY|ACCESS_?KEY"
    r"|CREDENTIAL|AUTH|COOKIE|SESSION|SALT|SIGNATURE|DSN",
    re.IGNORECASE,
)
_INT = re.compile(r"^[+-]?\d+$")
_BOOL_WORDS = frozenset({"true", "false", "1", "0", "yes", "no", "on", "off"})


@dataclass(frozen=True)
class EnvSpec:
    """One documented key from a ``.env.example`` file."""

    name: str
    example: str
    type: Optional[str]
    required: bool
    line: int


@dataclass(frozen=True)
class Diagnostic:
    """A contract violation; ``value`` is already masked when sensitive."""

    code: str
    key: str
    message: str
    value: Optional[str] = None


def is_sensitive(name: str, spec: Optional[EnvSpec] = None) -> bool:
    """Return whether values of ``name`` must be masked in diagnostics."""
    if spec is not None and spec.type == "secret":
        return True
    return _SENSITIVE_NAME.search(name) is not None


def _split_value(raw: str, line_no: int) -> Tuple[str, str]:
    """Split the right-hand side of an assignment into (value, comment)."""
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        quote = raw[0]
        end = raw.find(quote, 1)
        if end == -1:
            raise ValueError(f"line {line_no}: unterminated quoted value")
        rest = raw[end + 1 :].strip()
        if rest and not rest.startswith("#"):
            raise ValueError(f"line {line_no}: unexpected text after quoted value")
        return raw[1:end], rest[1:].strip()
    match = re.search(r"(^|\s)#", raw)
    if match is None:
        return raw, ""
    return raw[: match.start()].strip(), raw[match.end() :].strip()


def parse_env_example(text: str) -> Dict[str, EnvSpec]:
    """Parse ``.env.example`` text into specs keyed by name, in file order."""
    specs: Dict[str, EnvSpec] = {}
    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _ASSIGNMENT.match(stripped)
        if match is None:
            raise ValueError(f"line {line_no}: expected KEY=VALUE")
        name, raw_value = match.groups()
        value, comment = _split_value(raw_value, line_no)
        type_match = _TYPE_ANNOTATION.search(comment)
        value_type = type_match.group(1).lower() if type_match else None
        if value_type is not None and value_type not in SUPPORTED_TYPES:
            raise ValueError(f"line {line_no}: unknown type {value_type!r} for {name}")
        if name in specs:
            raise ValueError(f"line {line_no}: duplicate key {name}")
        specs[name] = EnvSpec(
            name=name,
            example=value,
            type=value_type,
            required=_OPTIONAL.search(comment) is None,
            line=line_no,
        )
    return specs


def _matches_type(value: str, value_type: Optional[str]) -> bool:
    if value_type == "int":
        return _INT.match(value.strip()) is not None
    if value_type == "bool":
        return value.strip().lower() in _BOOL_WORDS
    if value_type == "url":
        parts = urlsplit(value.strip())
        return bool(parts.scheme and parts.netloc)
    if value_type == "secret":
        return value != ""
    return True


def check_env_contract(
    specs: Mapping[str, EnvSpec], candidate: Mapping[str, str]
) -> List[Diagnostic]:
    """Validate ``candidate`` against ``specs``; diagnostics sorted by key and code."""
    diagnostics: List[Diagnostic] = []
    for name, spec in specs.items():
        if name not in candidate:
            if spec.required:
                diagnostics.append(
                    Diagnostic("missing", name, f"required key {name} is not set")
                )
            continue
        value = candidate[name]
        if not isinstance(value, str):
            raise TypeError(f"value for {name} must be a string")
        if not _matches_type(value, spec.type):
            shown = MASK if is_sensitive(name, spec) else value
            diagnostics.append(
                Diagnostic(
                    "type_mismatch",
                    name,
                    f"{name} expected {spec.type}, got {shown!r}",
                    shown,
                )
            )
    for name in candidate:
        if name not in specs:
            diagnostics.append(
                Diagnostic("extra", name, f"key {name} is not documented in .env.example")
            )
    return sorted(diagnostics, key=lambda d: (d.key, d.code))


def format_diagnostics(diagnostics: List[Diagnostic]) -> str:
    """Render diagnostics one per line as ``code: message``."""
    return "\n".join(f"{d.code}: {d.message}" for d in diagnostics)
